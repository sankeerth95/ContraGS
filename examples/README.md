# When does growing with shared parameters help?

This example uses the training moves of ContraGS on a small problem without any 3D. It runs on a CPU.

```bash
python -m examples.growing_units     # fit one picture in four ways
uv pip install matplotlib
python -m examples.figure            # repeat the whole study and draw the figure
```

![Fits of a picture, quality at equal memory, and recovery from a bad start](growing_units.png)

The target is a mostly empty picture with 32 color channels. It has five small objects at unknown places,
made of five materials. The model is a sum of units. Each unit has 5 private numbers for its position, size
and strength, and a spectrum of 32 numbers. It can keep its own spectrum or share one from a codebook.

**Units get stuck in the wrong place.** A unit that does not touch an object gets no gradient towards it.
If all units start at once, many stay in empty space (white dots, top row). A model that grows adds each
new unit where the error is large.

**Sharing pays for more units.** There are many units but few materials, so sharing spectra costs little
quality and leaves memory for almost four times as many units. All methods below store the same number of
values. PSNR in dB, mean of 16 pictures:

| Numbers stored | Separate, all at once | Separate, growing | Shared, all at once | Shared, growing |
| ---: | ---: | ---: | ---: | ---: |
| 1,184 | 19.3 | 19.2 | 21.8 | **24.2** |
| 2,368 | 21.0 | 23.4 | 25.3 | **29.5** |
| 4,736 | 23.5 | 32.4 | 31.1 | **39.5** |
| 7,104 | 26.3 | 44.4 | 37.8 | **48.3** |
| 9,472 | 28.5 | **53.9** | 44.1 | 52.3 |

**Growing escapes a bad start.** When all units start in one corner, the growing models find 43% (separate)
and 60% (shared) of the object area. The models that start at full size find about 10% (4,736 numbers).

**When it does not help.** Storing the visible pixels directly takes about 10,000 numbers. Near that size
memory is no longer scarce, and separate spectra fit better. Sharing also needs a shared part that is large
and repetitive, and growing has little to fix if the units already cover the target well at the start.

**Differences from ContraGS.** This example adds units where the error is large. ContraGS copies Gaussians
in proportion to their opacity, because in our tests on 3D scenes copying by error did not improve the test
photos. ContraGS also moves nearly invisible Gaussians at random, which did not help here.

Settings were chosen on other pictures than the 16 used for these results.
