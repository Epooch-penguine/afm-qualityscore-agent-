import numpy as np

from scipy.fft import fft2, fftshift
from scipy.stats import entropy

from skimage.metrics import structural_similarity as ssim
from skimage.filters import sobel
from skimage import exposure

import pywt


class AFMQualityScore:

    def __init__(self):
        pass

    # -------------------------
    # FFT features
    # -------------------------
    def fft_features(self, image):

        F = np.abs(fftshift(fft2(image))) ** 2

        h, w = F.shape
        cy, cx = h // 2, w // 2

        y, x = np.ogrid[:h, :w]

        r = np.sqrt((x - cx) ** 2 +
                    (y - cy) ** 2)

        rmax = r.max()

        low_mask = r < rmax * 0.2
        high_mask = r > rmax * 0.6

        low_energy = F[low_mask].sum()
        high_energy = F[high_mask].sum()

        snr_freq = low_energy / (high_energy + 1e-8)

        spec = F.ravel()
        spec /= spec.sum()

        spectral_entropy = entropy(spec)

        return {
            "snr_freq": snr_freq,
            "spectral_entropy": spectral_entropy
        }

    # -------------------------
    # Wavelet Features
    # -------------------------
    def wavelet_features(self, image):

        coeffs = pywt.wavedec2(
            image,
            wavelet="db4",
            level=3
        )

        entropies = []

        for c in coeffs[1:]:

            for band in c:

                p = np.abs(band).flatten()
                p = p / (p.sum() + 1e-12)

                entropies.append(
                    entropy(p + 1e-12)
                )

        return {
            "wavelet_entropy":
            np.mean(entropies)
        }

    # -------------------------
    # Line stability
    # -------------------------
    def line_consistency(self, image):

        corrs = []

        for i in range(image.shape[0] - 1):

            a = image[i]
            b = image[i + 1]

            if np.std(a) < 1e-6:
                continue

            if np.std(b) < 1e-6:
                continue

            c = np.corrcoef(a, b)[0, 1]
            corrs.append(c)

        if len(corrs) == 0:
            return 0

        return np.mean(corrs)

    # -------------------------
    # Sharpness
    # -------------------------
    def sharpness(self, image):

        g = sobel(image)

        return np.var(g)

    # -------------------------
    # Main Score
    # -------------------------
    def score(
        self,
        height_image,
        retrace_image=None
    ):

        img = height_image.astype(float)

        img = exposure.rescale_intensity(
            img,
            out_range=(0, 1)
        )

        fft_f = self.fft_features(img)

        wav_f = self.wavelet_features(img)

        line_f = self.line_consistency(img)

        sharp_f = self.sharpness(img)

        trace_retrace = 0.5

        if retrace_image is not None:

            retrace = exposure.rescale_intensity(
                retrace_image,
                out_range=(0, 1)
            )

            trace_retrace = ssim(
                img,
                retrace,
                data_range=1.0
            )

        # Normalize

        q1 = np.tanh(
            np.log10(
                fft_f["snr_freq"] + 1
            )
        )

        q2 = np.exp(
            -wav_f["wavelet_entropy"] / 10
        )

        q3 = np.clip(
            (line_f + 1) / 2,
            0,
            1
        )

        q4 = np.clip(trace_retrace, 0, 1)

        q5 = np.tanh(sharp_f * 20)

        score = (
            0.25 * q1 +
            0.20 * q2 +
            0.20 * q3 +
            0.20 * q4 +
            0.15 * q5
        )

        return {
            "quality_score": float(score),
            "fft_snr": float(
                fft_f["snr_freq"]
            ),
            "wavelet_entropy": float(
                wav_f["wavelet_entropy"]
            ),
            "line_consistency": float(
                line_f
            ),
            "trace_retrace": float(
                q4
            ),
            "sharpness": float(
                sharp_f
            )
        }
