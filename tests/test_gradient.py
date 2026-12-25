import numpy as np
from env.grid import EnvironmentFields


def test_glucose_direction_points_to_the_source():
    """La glucosa entra por x=0: lejos de la fuente, el gradiente debe apuntar hacia ella."""
    fields = EnvironmentFields(size=(30, 30))
    for _ in range(40):
        fields.step()
    direction = fields.glucose_direction(5, 15)
    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert direction[0] < -0.99
