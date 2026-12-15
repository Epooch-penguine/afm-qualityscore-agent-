import numpy as np

from quality_model import AFMQualityScore

# mock AFM image

N = 256

x = np.linspace(
    0,
    10*np.pi,
    N
)

X, Y = np.meshgrid(x, x)

signal = (
    np.sin(X)
    + 0.5*np.cos(Y)
)

noise = np.random.normal(
    0,
    0.15,
    (N, N)
)

image = signal + noise

model = AFMQualityScore()

result = model.score(image)

print(result)
