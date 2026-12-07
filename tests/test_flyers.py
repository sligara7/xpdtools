import pytest
from ophyd_async.core import (
    FlyMotorInfo,
    StaticPathProvider,
    UUIDFilenameProvider,
    get_mock_put,
    init_devices,
)
from panda_sim import HDFPandaWithCalc, add_pcomp_inp

from xpd_tools.flyers import (
    PandaPcompDirection,
    SingleAxisFlyableLogic,
    SingleAxisFlyscanInfo,
    TtlRoute,
    calculate_move_time_for_flyscan,
    construct_fly_info_models,
)


@pytest.mark.parametrize(
    "travel_distance, max_motor_velocity, num_images, acquire_period, expected_time",
    [
        (10.0, 2.0, 3, 0.2001, 5.0),
        (5.0, 1.0, 2, 0.1002, 5.0),
        (20.0, 5.0, 3, 0.3003, 4.0),
        (15.0, 3.0, 2, 0.25004, 5.0),
        (8.0, 4.0, 10, 0.5005, 5.005),
    ],
)
def test_calculate_move_time_for_flyscan(
    travel_distance: float,
    max_motor_velocity: float,
    num_images: int,
    acquire_period: float,
    expected_time: float,
):
    result = calculate_move_time_for_flyscan(
        travel_distance,
        max_motor_velocity,
        num_images,
        acquire_period,
    )
    assert pytest.approx(result, rel=1e-3) == expected_time


@pytest.mark.parametrize(
    "num_pulses, max_exposure_time, start_position,"
    " stop_position, encoder_resolution, max_motor_velocity,"
    " current_encoder_value, time_based,"
    " expected_flyer_info, expected_motor_info",
    [
        (
            11,
            0.1,
            0.0,
            100.0,
            0.1,
            50.0,
            0,
            False,
            SingleAxisFlyscanInfo(
                start=0,
                num_pulses=11,
                direction=PandaPcompDirection.POSITIVE,
                pulse_width=1,
                pulse_step=100,
                time_based=False,
                position_scale=0.1,
                position_offset=0.0,
            ),
            FlyMotorInfo(start_position=0.0, end_position=100.0, time_for_move=2.0),
        ),
        (
            5,
            0.2,
            90.0,
            0.0,
            0.1,
            30.0,
            0,
            False,
            SingleAxisFlyscanInfo(
                start=900,
                num_pulses=5,
                direction=PandaPcompDirection.NEGATIVE,
                pulse_width=1,
                pulse_step=225,
                time_based=False,
                position_scale=0.1,
                position_offset=0.0,
            ),
            FlyMotorInfo(start_position=90.0, end_position=0.0, time_for_move=3.0),
        ),
        (
            11,
            0.1,
            0.0,
            50.0,
            10.0,
            25.0,
            0,
            True,
            SingleAxisFlyscanInfo(
                start=0,
                num_pulses=11,
                direction=PandaPcompDirection.POSITIVE,
                pulse_width=0.101,
                pulse_step=0.2,
                time_based=True,
                position_scale=10.0,
                position_offset=0.0,
            ),
            FlyMotorInfo(start_position=0.0, end_position=50.0, time_for_move=2.0),
        ),
        (
            1801,
            0.05,
            0.0,
            180.0,
            360 / 70000,
            60.0,
            39240,
            True,
            SingleAxisFlyscanInfo(
                start=39240,
                num_pulses=1801,
                direction=PandaPcompDirection.POSITIVE,
                pulse_width=0.051,
                pulse_step=0.0510283,
                time_based=True,
                position_scale=360 / 70000,
                position_offset=-39240 * (360 / 70000),
            ),
            FlyMotorInfo(start_position=0.0, end_position=180.0, time_for_move=91.851),
        ),
    ],
)
def test_construct_fly_info_models(
    num_pulses: int,
    max_exposure_time: float,
    start_position: float,
    stop_position: float,
    encoder_resolution: float,
    max_motor_velocity: float,
    current_encoder_value: int,
    time_based: bool,
    expected_flyer_info: SingleAxisFlyscanInfo,
    expected_motor_info: FlyMotorInfo,
):
    flyer_info, motor_info = construct_fly_info_models(
        num_pulses,
        max_exposure_time,
        start_position,
        stop_position,
        encoder_resolution,
        max_motor_velocity,
        current_position=0.0,
        current_encoder_value=current_encoder_value,
        time_based=time_based,
    )
    assert flyer_info.start == expected_flyer_info.start
    assert flyer_info.num_pulses == expected_flyer_info.num_pulses
    assert flyer_info.direction == expected_flyer_info.direction
    assert flyer_info.pulse_width == pytest.approx(expected_flyer_info.pulse_width)
    assert flyer_info.pulse_step == pytest.approx(expected_flyer_info.pulse_step)
    assert flyer_info.time_based == expected_flyer_info.time_based
    assert flyer_info.position_scale == pytest.approx(
        expected_flyer_info.position_scale
    )
    assert flyer_info.position_offset == pytest.approx(
        expected_flyer_info.position_offset
    )
    assert motor_info.start_position == pytest.approx(
        expected_motor_info.start_position
    )
    assert motor_info.end_position == pytest.approx(expected_motor_info.end_position)
    assert motor_info.time_for_move == pytest.approx(expected_motor_info.time_for_move)


@pytest.mark.parametrize(
    "num_pulses, max_exposure_time, start_position,"
    " stop_position, encoder_resolution, max_motor_velocity,"
    " current_encoder_value, expected_match",
    [
        # travel_counts=1000, num_pulses-1=6 -> 1000 % 6 != 0
        (7, 0.1, 0.0, 100.0, 0.1, 50.0, 0, "not evenly divisible"),
        # travel_counts=10, num_pulses-1=10 -> 10 < 10*2=20
        (11, 0.1, 0.0, 1.0, 0.1, 50.0, 0, "less than the minimum required"),
    ],
)
def test_construct_fly_info_models_raises(
    num_pulses: int,
    max_exposure_time: float,
    start_position: float,
    stop_position: float,
    encoder_resolution: float,
    max_motor_velocity: float,
    current_encoder_value: int,
    expected_match: str,
):
    with pytest.raises(ValueError, match=expected_match):
        construct_fly_info_models(
            num_pulses,
            max_exposure_time,
            start_position,
            stop_position,
            encoder_resolution,
            max_motor_velocity,
            current_position=0.0,
            current_encoder_value=current_encoder_value,
        )


@pytest.mark.parametrize(
    "current_position, current_encoder_value, start_position, stop_position,"
    " expected_start, expected_offset",
    [
        (183.0, 198353, 0.0, 360.0, -4980, 4.4823),
        (183.0, 198353, 1.0, 361.0, -3869, 4.4823),
        # Negative scan
        (183.0, 198353, 361.0, 1.0, 396131, 4.4823),
        # Multi-revolution motor position and a large counter offset
        (946.0, -1_234_567_890, 1.0, 361.0, -1_235_617_890, 1_112_057.101),
    ],
)
def test_construct_fly_info_models_relative_to_reading(
    current_position: float,
    current_encoder_value: int,
    start_position: float,
    stop_position: float,
    expected_start: int,
    expected_offset: float,
):
    encoder_resolution = 0.0009
    flyer_info, _ = construct_fly_info_models(
        num_pulses=11,
        max_exposure_time=0.01,
        start_position=start_position,
        stop_position=stop_position,
        encoder_resolution=encoder_resolution,
        max_motor_velocity=100.0,
        current_position=current_position,
        current_encoder_value=current_encoder_value,
    )
    assert flyer_info.start == expected_start
    assert flyer_info.pulse_step == 40_000
    assert flyer_info.position_offset == pytest.approx(expected_offset)
    # The captured position at the first trigger is the start position
    assert flyer_info.start * encoder_resolution + flyer_info.position_offset == (
        pytest.approx(start_position, abs=1e-3)
    )


def test_pcomp_start_does_not_depend_on_where_the_motor_is():
    """The start must land on the same encoder count whatever the motor reads."""
    encoder_resolution = 0.0009
    # Encoder is at 1000 counts when the motor is at 0 degrees
    starts = set()
    for current_position in (0.0, 1.0, 183.0, 946.0):
        flyer_info, _ = construct_fly_info_models(
            num_pulses=11,
            max_exposure_time=0.01,
            start_position=1.0,
            stop_position=361.0,
            encoder_resolution=encoder_resolution,
            max_motor_velocity=100.0,
            current_position=current_position,
            current_encoder_value=1000 + round(current_position / encoder_resolution),
        )
        starts.add(flyer_info.start)
    assert starts == {1000 + 1111}


@pytest.fixture
async def panda(tmp_path) -> HDFPandaWithCalc:
    path_provider = StaticPathProvider(UUIDFilenameProvider(), tmp_path)
    async with init_devices(mock=True):
        panda = HDFPandaWithCalc("PANDA:", path_provider)
    await add_pcomp_inp(panda)
    return panda


def _flyscan_info(**kwargs) -> SingleAxisFlyscanInfo:
    return SingleAxisFlyscanInfo(
        start=0,
        num_pulses=12,
        direction=PandaPcompDirection.POSITIVE,
        pulse_width=0.01,
        pulse_step=0.02,
        time_based=True,
        **kwargs,
    )


async def _prepare(panda: HDFPandaWithCalc, info: SingleAxisFlyscanInfo) -> None:
    flyer = SingleAxisFlyableLogic(panda, 1).with_device()
    await flyer.stage()
    await flyer.prepare(info)


async def test_prepare_routes_ttls(panda: HDFPandaWithCalc):
    routes = [
        TtlRoute(ttl_out=3, divisor=1),
        TtlRoute(ttl_out=1, divisor=4, div_block=1),
    ]
    await _prepare(panda, _flyscan_info(ttl_routes=routes))

    assert await panda.ttlout[3].val.get_value() == "PULSE1.OUT"
    assert await panda.ttlout[1].val.get_value() == "DIV1.OUTD"
    # A wired TTL output no detector uses gets no triggers.
    assert await panda.ttlout[2].val.get_value() == "ZERO"
    div = panda.div[1]
    assert await div.divisor.get_value() == 4.0
    assert await div.first_pulse.get_value() == "OutD"
    assert await div.inp.get_value() == "PULSE1.OUT"
    assert await div.enable.get_value() == "PCAP.ACTIVE"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"divisor": 4},
        {"divisor": 1, "div_block": 1},
        {"divisor": 0},
    ],
)
def test_ttl_route_rejects_inconsistent_divisor(kwargs):
    with pytest.raises(ValueError):
        TtlRoute(ttl_out=1, **kwargs)


async def test_prepare_without_routes_leaves_ttls(panda: HDFPandaWithCalc):
    await _prepare(panda, _flyscan_info())
    assert [await panda.ttlout[n].val.get_value() for n in (1, 2, 3)] == [
        "DIV1.OUTD",
        "DIV2.OUTD",
        "PULSE1.OUT",
    ]
    get_mock_put(panda.div[1].divisor).assert_not_called()
