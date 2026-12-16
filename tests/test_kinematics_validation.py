import numpy as np
import pytest

from magbotsim import GripperMagBotsAPM4330, SixDPlatformMagBotsAPM4330


@pytest.fixture(params=['platform', 'gripper'])
def kinematics(request, monkeypatch):
    """Exercise the shared input contract without permitting accidental calibration on invalid inputs."""
    if request.param == 'platform':
        magbot = SixDPlatformMagBotsAPM4330(num_magbots=1, num_movers=2)
        return magbot.platformSetPose2MoverSetPose, magbot.moverSetPose2PlatformSetPose, 6, 2

    def unexpected_calibration(*args, **kwargs):
        pytest.fail('Invalid input must be rejected before calibration.')

    magbot = GripperMagBotsAPM4330(num_magbots=1, num_movers=3)
    monkeypatch.setattr(magbot, '_ensure_finger_calibration', unexpected_calibration)
    return magbot.gripperSetPose2MoverSetPose, magbot.moverSetPose2GripperSetPose, 7, 3


@pytest.mark.parametrize('direction', ['ik', 'fk'])
@pytest.mark.parametrize('invalid_shape', ['unbatched', 'extra_dimension', 'missing_column', 'extra_column'])
def test_kinematics_rejects_invalid_pose_shapes(kinematics, direction, invalid_shape):
    ik, fk, pose_width, mover_count = kinematics
    shape = [2, pose_width] if direction == 'ik' else [2, mover_count, 6]
    if invalid_shape == 'unbatched':
        shape = shape[1:]
    elif invalid_shape == 'extra_dimension':
        shape.insert(1, 1)
    else:
        shape[-1] += -1 if invalid_shape == 'missing_column' else 1
    with pytest.raises(ValueError, match='shape'):
        if direction == 'ik':
            ik(np.zeros(shape), 0.001)
        else:
            fk(np.zeros(shape))


@pytest.mark.parametrize('direction', ['ik', 'fk'])
@pytest.mark.parametrize('column', [0, 3, 5])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_kinematics_rejects_nonfinite_pose_values(kinematics, direction, column, value):
    ik, fk, pose_width, mover_count = kinematics
    poses = np.zeros((2, pose_width)) if direction == 'ik' else np.zeros((2, mover_count, 6))
    poses[1, ..., column] = value
    with pytest.raises(ValueError, match='finite'):
        if direction == 'ik':
            ik(poses, 0.001)
        else:
            fk(poses)


@pytest.mark.parametrize('heights', [np.zeros((2, 1)), np.zeros(3), np.array([0.001]), np.nan, np.array([0.001, np.inf])])
def test_ik_rejects_invalid_mover_heights(kinematics, heights):
    ik, _, pose_width, _ = kinematics
    with pytest.raises(ValueError, match='heights'):
        ik(np.zeros((2, pose_width)), heights)
