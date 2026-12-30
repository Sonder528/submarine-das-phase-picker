# Following Figure 2 from an input crop to two arrival times

Run `python make_article.py --all --pdf-only` to create the CSV files below in `build/values/`. The [model](picker/model.py) implements the sampler and the [interval rule](picker/readout.py) turns probabilities into picks. Array indices start at zero. Heads in the paper are numbered 1–4.

## Figure 2a and Equation (1)

A waveform `X[n,c]` contains the amplitude at sample `n` on fibre channel `c`. The model applies a class softmax at each position, giving the probabilities of background, P and S. Fixing a phase and a channel gives one probability trace. The selection rule returns a set of sample indices. Dividing each index by 100 Hz converts it to seconds from the start of the record.

Figure 2 uses a training crop of KKFLS recording 11707188 starting at time zero on channel 3293. In the table, the first dimension is time and the second is position along the fibre. PyTorch stores the feature dimension before these two dimensions.

| Stage | Grid | Features | Connection |
| --- | --- | ---: | --- |
| Input | 2,048 × 1,024 | 1 | 20.48 seconds |
| E1 | 512 × 256 | 16 | Skip to D1 |
| E2 and E2′ | 128 × 64 | 32 | The updated E2′ goes to E3 and D2 |
| E3 | 32 × 16 | 64 | Skip to D3 |
| E4 | 8 × 4 | 128 | Skip to D4 |
| E5 | 2 × 1 | 256 | Input to D4 |
| D4, D3, D2, D1 | Same grids as E4, E3, E2, E1 | 128, 64, 32, 16 | Widths before concatenation. Each skip doubles the width. |
| Class probabilities | 2,048 × 1,024 | 3 | Background, P, S |

For example, the first stride-four convolution uses a 7 × 7 kernel and three cells of padding on either side. The time length becomes `floor((2048 + 2×3 − 7)/4) + 1 = 512`. The 16 filters produce 16 feature maps. Each encoder stage also has a stride-one convolution that preserves its grid.

## Equations (2) and (3)

- Reference moveout is the neighbouring arrival time minus the centre arrival time on the same curve. Positive moveout means the neighbour is later. The largest training 99th percentile across phase and separation groups was 98 native samples. The bound is `ceil(98 / 16) = 7` feature rows. The learned shifts can take fractional values.
- For each curve, select up to 64 evenly spaced ranks among the labelled channels, rounding down. A signal window includes the nearest sample and 50 samples on either side. Clip at record boundaries. The background slice ends before `floor(earliest reference sample − 500)` across the recording, with the stop clipped to zero. A background shorter than 256 samples leaves the curve unrated.
- Compute mean square amplitude separately in both windows, floor both powers at 10⁻²⁰ and take 10 times the base-10 logarithm of their ratio. The median of those channel contrasts gives the curve contrast. Use the phase-specific training tertile before rounding. All labelled channels of a qualifying curve count towards weak recall.

[check_protocol.py](evaluation/check_protocol.py) implements the contrast calculation, checks four measured sets of channel powers and recovers the cutoffs from the training contrasts. It also verifies the Table 1 counts behind the abstract.

## Figure 2b and Equations (4)–(8)

The query at E2 row `t = 55` and column `x = 32` represents `55 × 0.16 = 8.80` seconds and channel `3293 + 16 × 32 = 3805`. The square marks the centre. The green dots are neighbouring reads. Time increases to the right. The largest channel number is at the top.

| Symbol | Meaning | Where to look |
| --- | --- | --- |
| $h,d,\ell$ | Head, spatial offset on E2, and original channel offset $\ell=16d$ | `LocalAlignmentAttention.offsets` and `Fig2b_attention.csv` |
| $b_{h,d}$ | The bounded output of a 3 × 3 convolution followed by tanh. It affects both sampling and scoring. | `offset_bias` and the `bias` column |
| $t_{h,d}$ | E2 sampling row. The centre stays at $t$. Neighbours use $t+7b_{h,d}$. | `center_shift_mask`, `read_time_s` and `offset_s` |
| $Q,K,V$ | Query and key from layer-normalised E2, value from the original E2. Each head has $D=8$ components. | `qk` and `value` |
| $k,\lambda,\widetilde K,\widetilde V$ | Lower row, interpolation fraction, interpolated key and value | `sample_in_time` and `Sec3_interpolation.csv` |
| $\rho,e,a$ | Learned relative bias, pre-softmax score and normalised attention weight | `relative_bias`, `score` and `weight` |
| $\mathcal D_h$ | Offsets with both coordinates inside the grid. Weights sum to one over this set. | `valid` in `sample_in_time` |
| $\Delta V_h$ | Weighted sum of the sampled values minus the unshifted centre value | `context`, `centre_values` and `delta` in [the trace](evaluation/data/trace_11707188.npz) |
| $W_O,\gamma,\mathrm{E2}'$ | Pointwise projection of four concatenated updates, scalar gain, and original E2 plus the scaled correction | `proj` and `gain` |

The 20 convolution outputs are ordered by head. The five outputs of each head correspond to offsets −8, −4, 0, +4, +8 in that order. The first filter predicts the value used for head 1 at offset −8. Its 288 weights cover 3 × 3 positions and 32 features. Each filter has one additional bias. The centre mask affects displacement only.

### A measured head-1 calculation

| E2 offset | Channel | Predicted bias | Read time (s) | Attention weight | First value component |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −8 | 3677 | 0.781694 | 9.675498 | 0.348418 | 0.281965 |
| −4 | 3741 | 0.979688 | 9.897250 | 0.264517 | 0.338277 |
| 0 | 3805 | −0.709829 | 8.800000 | 0.049450 | 0.112519 |
| +4 | 3869 | 0.473304 | 9.330100 | 0.213871 | 0.185409 |
| +8 | 3933 | −0.068941 | 8.722786 | 0.123744 | 0.086287 |

1. The read on channel 3933 occurs at E2 row 54.517413. The interpolation fraction is 0.517413. Interpolating between −0.036191 and 0.200521 gives 0.086287 in the first component.
2. The attention softmax compares the five scores within the head. Its weight for channel 3933 is 0.123744. This weight determines how much the interpolated vector contributes to the weighted sum.
3. The weighted sum has first component 0.243617. Subtracting the centre value gives `0.243617 − 0.112519 = 0.131098`. Concatenate four eight-component updates, project the result to 32 dimensions, multiply by the gain and add the original E2 vector.
4. Setting the shifts to zero in this fitted example gives 0.195298 for the first component of the weighted sum. The same-time control in Table 1 was trained separately.

The 9,961 added parameters comprise 64 for layer normalisation, 2,048 for query and key projections, 1,024 for the value projection, 5,780 for the bias convolution, 20 relative biases, 1,024 for the output projection and one scalar gain.

The [trace replay](scripts/check_figure_trace.py) reconstructs the measured values from the fitted model. The [grid check](evaluation/check_sampling_grid.py) tests a small deterministic array with one to five valid columns, including exact grid boundaries.

## Figure 2c and Equation (9)

For a fixed phase and channel, a sample is active when its probability exceeds the float32 threshold $\tau=0.30$. Between consecutive active indices, $g_i=n_{i+1}-n_i-1$ counts inactive samples. A and B are the two run maxima. If $g_i\le G=10$, the runs belong to one interval, so the illustrated higher peak B wins. Eleven inactive samples separate them. Ties go to the earliest maximum. Empty traces return no picks.

On channel 3805, the P and S traces in `Fig2a_P_S.csv` yield samples 903 and 1680, or **9.03 s and 16.80 s**. The query at 8.80 s identifies an internal feature used during inference. The two picks come from the output probability traces.

## Equation (10) and Figures 1, 3–5

At a fixed tolerance, $N$ counts references, $M$ matches and $U$ unmatched picks. Recall is $M/N$ and F1 is $2M/(N+M+U)$. The labelled-channel and full-output F1 scores differ in which unmatched picks enter $U$. The ±0.1 s evaluation tolerance and the ten-sample merging limit are independent settings.

Residuals equal pick time minus reference time. Figures 1, 3 and 5 show individual cable sections. Figure 4 plots differences from the adapted backbone by earthquake, with the pooled difference and paired 95% interval. The abstract uses the equal-capacity same-time control. See the [comparison table](README.md#read-the-comparisons).
