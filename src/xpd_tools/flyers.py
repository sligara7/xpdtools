"""Flyer classes for XPD beamline at NSLS-II."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable
from typing import Any

from nslsii.ophyd_async.devices import Xspress3Detector
from ophyd_async.core import (
    KICKED_OFF,
    ConfinedModel,
    FlyableLogic,
    FlyMotorInfo,
    WatcherUpdate,
    wait_for_value,
)
from ophyd_async.epics.adkinetix import KinetixDetector
from ophyd_async.fastcs.panda import CommonPandaBlocks, PandaPcompDirection
from pydantic import model_validator

from xpd_tools.detectors.dexela import DexelaDetector
from xpd_tools.detectors.pilatus4 import Pilatus4Detector

#: PandA TTL outputs wired to detectors (``MultiTrigMultiDetV1.yaml``). TTL1 is the
#: Pilatus, TTL2 the Xspress3 and TTL3 the Kinetix (iris).
PANDA_TTL_OUTPUTS = (1, 2, 3, 4)

#: PandA pulse dividers (DIV blocks) available to slow detectors' triggers.
PANDA_DIV_BLOCKS = (1, 2)

#: The PandA output every detector trigger derives from.
BASE_TRIGGER = "PULSE1.OUT"


#: The PandA TTL output each kind of detector is wired to at the TOMO endstation.
DEFAULT_TTL_OUT: dict[type, int] = {
    Pilatus4Detector: 1,
    Xspress3Detector: 2,
    KinetixDetector: 3,
    DexelaDetector: 4,
}


def default_ttl_out(detector: object) -> int | None:
    """Return the PandA TTL output a detector is wired to, or None if unknown.

    Parameters
    ----------
    detector : object
        A detector.

    Returns
    -------
    int | None
        The TTL output for the detector's kind, from :data:`DEFAULT_TTL_OUT`.
    """
    for kind, ttl_out in DEFAULT_TTL_OUT.items():
        if isinstance(detector, kind):
            return ttl_out
    return None


def check_position_triggers(travel_counts: int, num_pulses: int) -> None:
    """Check that ``num_pulses`` position triggers fit in ``travel_counts``.

    Parameters
    ----------
    travel_counts : int
        The encoder counts the motor travels over the scan.
    num_pulses : int
        The number of pulses the PandA sends.

    Raises
    ------
    ValueError
        If there is fewer than 2 pulses, the travel is not a whole number of counts
        per step, or there are fewer than two counts per step (one live, one dead).
    """
    num_steps = num_pulses - 1
    if num_steps < 1:
        raise ValueError(f"A flyscan needs at least 2 pulses, got {num_pulses}.")
    if travel_counts % num_steps != 0:
        raise ValueError(
            f"Travel distance in counts ({travel_counts}) is not evenly divisible "
            f"by the number of steps ({num_steps})."
        )
    if travel_counts < num_steps * 2:
        raise ValueError(
            f"Travel distance in counts ({travel_counts}) is less than the minimum"
            f" required for the number of pulses ({num_pulses}). At least two "
            f"counts are required between each pulse, one for livetime, one "
            f"for deadtime({2 * num_steps})."
        )


class TtlRoute(ConfinedModel):
    """Where one TTL output takes its triggers from during a flyscan.

    Attributes
    ----------
    ttl_out : int
        The PandA TTL output, one of :data:`PANDA_TTL_OUTPUTS`.
    divisor : int
        Every how many base pulses (``PULSE1.OUT``) this TTL fires, from the first.
    div_block : int | None
        The DIV block dividing the base pulses; None when ``divisor`` is 1 and the
        TTL is fed ``PULSE1.OUT`` directly.
    """

    ttl_out: int
    divisor: int = 1
    div_block: int | None = None

    @model_validator(mode="after")
    def _check_div_block(self) -> "TtlRoute":
        if self.divisor < 1:
            raise ValueError(f"divisor must be at least 1, got {self.divisor}.")
        if self.divisor > 1 and self.div_block is None:
            raise ValueError(f"A divisor of {self.divisor} requires a div_block.")
        if self.divisor == 1 and self.div_block is not None:
            raise ValueError(
                f"A divisor of 1 is fed PULSE1.OUT directly; div_block "
                f"{self.div_block} must be None."
            )
        return self


class SingleAxisFlyscanInfo(ConfinedModel):
    """Information for a single axis flyscan.

    Attributes
    ----------
    start : int
        The start position for the flyscan, in encoder counts
    num_pulses : int
        The number of pulses to send during the flyscan
    direction : PandaPcompDirection
        The direction of the flyscan, either positive or negative
    pulse_width : float | int
        The width of each pulse, in counts for position based scans, s for time based
    pulse_step : float | int
        The step between pulses, in counts for position based scans, s for time based
    time_based : bool
        If true, equally spaced in time triggers. Otherwise, equally spaced in position
    ttl_routes : list[TtlRoute]
        How each detector's TTL output is fed from the base pulses. Empty leaves the
        TTL outputs and DIV blocks as they are.
    """

    start: int
    num_pulses: int
    direction: PandaPcompDirection
    pulse_width: float | int
    pulse_step: float | int
    time_based: bool
    position_dataset_name: str = "Angle"
    position_dataset_units: str = "deg"
    position_scale: float = 1.0
    position_offset: float = 0.0
    ttl_routes: list[TtlRoute] = []


class SingleAxisFlyableLogic(FlyableLogic[SingleAxisFlyscanInfo, None]):
    """Controller for a single axis flyscan.

    The PandA is wired with one chain per encoder axis, INENCn -> CALCn -> PCOMPn.
    Every PCOMPn.OUT is ORed together into PULSE1, which alone drives the
    detector TTL outputs and PCAP. Scanning another axis therefore only selects
    which numbered blocks to program, with no rewiring of the PandA.

    Parameters
    ----------
    panda : CommonPandaBlocks
        The PandA producing the triggers.
    panda_encoder : int, default 1
        Encoder axis of the scanned motor: position compare and the position
        calculation use the PCOMP and CALC blocks with this number. PULSE1 is
        shared by all axes and always drives the capture.
    """

    def __init__(self, panda: CommonPandaBlocks, panda_encoder: int = 1) -> None:
        self.panda = panda
        self._panda_encoder = panda_encoder
        self.pcomp = panda.pcomp[1]
        self.calc = panda.calc[panda_encoder]  # type: ignore
        self.pulse = panda.pulse[1]

    async def prepare_to_fly(
        self,
        name: str,
        value: SingleAxisFlyscanInfo,
        previous_ctx: None,
    ) -> AsyncGenerator[None | WatcherUpdate, None]:
        yield None  # no context to carry from prepare to fly
        pcomp = self.pcomp
        pulse = self.pulse
        calc = self.calc
        coros = [
            pcomp.dir.set(value.direction),
            pcomp.start.set(value.start),
            calc.out_dataset.set(value.position_dataset_name),
            calc.out_units.set(value.position_dataset_units),
            calc.out_scale.set(value.position_scale),
            calc.out_offset.set(value.position_offset),
            self.pcomp.inp.set(f"CALC{self._panda_encoder}.OUT"),  # type: ignore
        ]
        if not value.time_based:
            coros.extend(
                [
                    pcomp.pulses.set(value.num_pulses),
                    pcomp.width.set(int(value.pulse_width)),
                    pcomp.step.set(int(value.pulse_step)),
                    pulse.pulses.set(1),
                    # TODO: Come up with how we can get always valid values
                    # for these. Must be shorter than the pcomp pulses.
                    pulse.width.set(0.000001),
                    pulse.step.set(0.000002),
                ]
            )
        else:
            coros.extend(
                [
                    pcomp.pulses.set(1),
                    pcomp.width.set(1),
                    pcomp.step.set(2),
                    pulse.pulses.set(value.num_pulses),
                    pulse.width.set(value.pulse_width),
                    pulse.step.set(value.pulse_step),
                ]
            )
        coros.extend(self._route_ttls(value.ttl_routes))
        await asyncio.gather(*coros)

    def _route_ttls(self, routes: list[TtlRoute]) -> list[Awaitable[Any]]:
        """Return the sets that route each TTL output to its detector's triggers.

        A TTL output with divisor 1 is fed the base pulses directly. Any other is fed
        from its DIV block, which divides the base pulses and passes the first one,
        so every detector's first trigger comes with the first base pulse. Wired
        TTL outputs no route uses are switched off.
        """
        if not routes:
            return []
        coros: list[Awaitable[Any]] = []
        used = set()
        for route in routes:
            used.add(route.ttl_out)
            ttlout = self.panda.ttlout[route.ttl_out]  # type: ignore
            if route.div_block is None:
                coros.append(ttlout.val.set(BASE_TRIGGER))
                continue
            div = self.panda.div[route.div_block]  # type: ignore
            coros.extend(
                [
                    div.inp.set(BASE_TRIGGER),
                    div.enable.set("PCAP.ACTIVE"),
                    div.first_pulse.set("OutD"),
                    div.divisor.set(float(route.divisor)),
                    ttlout.val.set(f"DIV{route.div_block}.OUTD"),
                ]
            )
        for ttl_out in PANDA_TTL_OUTPUTS:
            if ttl_out not in used:
                coros.append(self.panda.ttlout[ttl_out].val.set("ZERO"))  # type: ignore
        return coros

    async def fly(self, ctx: None) -> AsyncGenerator[KICKED_OFF | WatcherUpdate, None]:
        await wait_for_value(self.pcomp.active, True, timeout=1)
        yield KICKED_OFF
        await wait_for_value(self.pcomp.active, False, timeout=None)

    async def ensure_stopped(self) -> None:
        # PCAP enables position compare, so the PandA's own unstage (disarm) stops
        # it. The flyer is unstaged before the PandA, so it must not wait here.
        pass


def calculate_move_time_for_flyscan(
    travel_distance: float,
    max_motor_velocity: float,
    num_images: int,
    acquire_period: float,
) -> float:
    """Calculate the time for a motor move during a flyscan.

    The motor travel and acquisition happen concurrently. The total time is
    whichever takes longer: the motor travel time or the total acquisition time.

    Parameters
    ----------
    travel_distance : float
        The distance the motor will travel during the flyscan.
    max_motor_velocity : float
        The maximum velocity of the motor.
    num_images : int
        The number of images to acquire during the flyscan.
    acquire_period : float
        The acquisition period for a single image, including any overhead.

    Returns
    -------
    float
        The time for the motor move during the flyscan.
    """
    fastest_possible_move_time = travel_distance / max_motor_velocity
    total_acq_time = num_images * acquire_period

    return max(fastest_possible_move_time, total_acq_time)


def construct_fly_info_models(
    num_pulses: int,
    max_exposure_time: float,
    start_position: float,
    stop_position: float,
    encoder_resolution: float,
    max_motor_velocity: float,
    current_position: float,
    current_encoder_value: int,
    acq_time_overhead: float = 0.001,
    time_based: bool = False,
    position_dataset_name: str = "Angle",
    position_dataset_units: str = "deg",
) -> tuple[SingleAxisFlyscanInfo, FlyMotorInfo]:
    """Construct the fly info models for a single axis flyscan.

    The PandA encoder value and the EPICS motor position are read together, and the
    position compare start is placed relative to that pair. The captured position
    is scaled so that it matches the EPICS motor position.

    Parameters
    ----------
    num_pulses : int
        The number of pulses to send during the flyscan.
    max_exposure_time : float
        The maximum exposure time for a single image.
    start_position : float
        The start position of the flyscan.
    stop_position : float
        The stop position of the flyscan.
    encoder_resolution : float
        The resolution of the encoder in degrees per count.
    max_motor_velocity : float
        The maximum velocity of the motor.
    current_position : float
        The EPICS motor position when ``current_encoder_value`` was read.
    current_encoder_value : int
        The PandA encoder value (position compare input) at ``current_position``.
    acq_time_overhead : float, default 0.001
        An overhead time per image to add to each acquisition.
    time_based : bool, default False
        If true, equally spaced in time triggers. Otherwise, equally spaced in position.
    position_dataset_name : str, default "Angle"
        The name of the dataset for the position values.
    position_dataset_units : str, default "deg"
        The units of the dataset for the position values.

    Returns
    -------
    tuple[SingleAxisFlyscanInfo, FlyMotorInfo]
        The fly info models for a single axis flyscan.
    """
    # Get the start position in PandA encoder counts, relative to the encoder value
    # read at the current motor position.
    start_in_counts = current_encoder_value + round(
        (start_position - current_position) / encoder_resolution
    )

    # Compute the number of encoder counts the motor will travel during the flyscan,
    # and the time it will take to complete the move.
    travel_counts = abs(round((stop_position - start_position) / encoder_resolution))
    move_time = calculate_move_time_for_flyscan(
        abs(stop_position - start_position),
        max_motor_velocity,
        num_pulses,
        max_exposure_time + acq_time_overhead,
    )

    # Subtract one from pulses because the num of steps is one less than
    # the number of pulses.
    num_steps = num_pulses - 1

    if not time_based:
        check_position_triggers(travel_counts, num_pulses)
        pulse_width = 1
        pulse_step = travel_counts // num_steps
    else:
        pulse_width = max_exposure_time + acq_time_overhead
        pulse_step = move_time / num_steps

    # Construct the fly info models for the single axis flyscan.
    flyer_info = SingleAxisFlyscanInfo(
        start=start_in_counts,
        num_pulses=num_pulses,
        direction=PandaPcompDirection.POSITIVE
        if stop_position > start_position
        else PandaPcompDirection.NEGATIVE,
        pulse_width=pulse_width,
        pulse_step=pulse_step,
        time_based=time_based,
        position_dataset_name=position_dataset_name,
        position_dataset_units=position_dataset_units,
        position_scale=encoder_resolution,
        position_offset=current_position - current_encoder_value * encoder_resolution,
    )

    motor_info = FlyMotorInfo(
        start_position=start_position,
        end_position=stop_position,
        time_for_move=move_time,
    )
    return flyer_info, motor_info
