import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Computing Posterior Expectations and Monte Carlo Error",
)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import altair as alt
    from scipy import stats

    # colour roles used in every chart
    C_INK, C_MUT = "#0b0b0b", "#52514e"
    C_DIRECT, C_IS, C_MCMC, C_TAIL, C_BAD = "#0b0b0b", "#2a78d6", "#1baf7a", "#eda100", "#eb6834"

    def md_table(df):
        """Render a small polars DataFrame as a clean markdown table."""
        head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
        body = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in df.iter_rows())
        return mo.md(head + body)

    def autocorr(x, max_lag=None):
        """Autocorrelation of every row of x (R, S) via FFT."""
        x = np.atleast_2d(x)
        n = x.shape[1]
        xc = x - x.mean(1, keepdims=True)
        f = np.fft.rfft(xc, n=2 * n, axis=1)
        ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n]
        ac = ac / np.where(ac[:, :1] == 0, 1, ac[:, :1])
        return ac if max_lag is None else ac[:, : max_lag + 1]

    def geyer_ess(x):
        """Effective sample size per row (Geyer's initial positive sequence)."""
        x = np.atleast_2d(x)
        n = x.shape[1]
        if np.all(x.std(1) == 0):
            return np.ones(x.shape[0])
        rho = autocorr(x)
        m = (n - 1) // 2
        pairs = rho[:, 0 : 2 * m : 2] + rho[:, 1 : 2 * m : 2]
        keep = np.cumprod(pairs > 0, axis=1).astype(bool)
        tau = np.maximum(-1 + 2 * np.where(keep, pairs, 0).sum(1), 1 / np.log10(n))
        return n / tau

    def rw_metropolis(a, b, step, R, S, burn, start, rng):
        """R parallel random-walk Metropolis chains targeting Beta(a, b)."""
        lt = lambda t: (a - 1) * np.log(t) + (b - 1) * np.log1p(-t)
        x = np.full(R, float(start))
        lp = lt(x)
        out = np.empty((R, S))
        acc = np.zeros(R)
        for it in range(burn + S):
            prop = x + step * rng.standard_normal(R)
            ok = (prop > 0) & (prop < 1)
            lpp = np.full(R, -np.inf)
            lpp[ok] = lt(prop[ok])
            accept = np.log(rng.uniform(size=R)) < lpp - lp
            x = np.where(accept, prop, x)
            lp = np.where(accept, lpp, lp)
            if it >= burn:
                out[:, it - burn] = x
                acc += accept
        return out, acc / S

    def snis(t, a, b, aq, bq, h):
        """Self-normalised importance sampling for rows of t ~ Beta(aq, bq)."""
        t = np.atleast_2d(t)
        logw = (a - 1) * np.log(t) + (b - 1) * np.log1p(-t) - stats.beta.logpdf(t, aq, bq)
        w = np.exp(logw - logw.max(1, keepdims=True))
        wn = w / w.sum(1, keepdims=True)
        hv = h(t)
        est = (wn * hv).sum(1)
        se = np.sqrt((wn**2 * (hv - est[:, None]) ** 2).sum(1))
        ess = 1 / (wn**2).sum(1)
        return est, se, ess, wn

    return (
        C_BAD,
        C_DIRECT,
        C_INK,
        C_IS,
        C_MCMC,
        C_MUT,
        C_TAIL,
        alt,
        autocorr,
        geyer_ess,
        md_table,
        mo,
        np,
        pl,
        rw_metropolis,
        snis,
        stats,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Computing Posterior Expectations and Assessing Monte Carlo Error
    ### Direct Sampling, Importance Sampling, and Markov Chain Monte Carlo

    **Kutay Doğan · Yağmur Deniz Gülbaz**

    **Research question:** how do direct Monte Carlo, importance sampling and MCMC differ in the precision they achieve for the **same** posterior quantity?

    - Running example: a movie with 9 likes out of 10 votes, prior $\operatorname{Beta}(7,3)$
    - Conjugate model → exact answers known → true Monte Carlo error can be measured
    - Every chart below is recomputed live when a slider moves
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 1. Introduction

    Bayesian summaries are expectations under the posterior.

    $$
    \mu_h=\mathbb E\{h(\theta)\mid y\}=\int h(\theta)\,p(\theta\mid y)\,d\theta
    $$

    - $h(\theta)=\theta$ → posterior mean
    - $h(\theta)=\mathbf 1\{\theta>c\}$ → posterior probability $P(\theta>c\mid y)$ (indicator: 1 if true, 0 otherwise)
    - Usually no closed form in realistic models → replace the integral by an **average over random draws**
    - Every such average has a random **Monte Carlo error**, which we must measure and report
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 2. Analytical Benchmark: the Conjugate Beta–Binomial Model

    $$
    p(\theta\mid y)\propto\underbrace{\theta^{y}(1-\theta)^{n-y}}_{\text{likelihood}}\,
    \underbrace{\theta^{a-1}(1-\theta)^{b-1}}_{\text{prior}}
    \quad\Longrightarrow\quad
    \theta\mid y\sim\operatorname{Beta}(a+y,\ b+n-y)
    $$

    - Likes add to $a$, dislikes add to $b$ → same family as the prior (**conjugate**)

    $$
    \mathbb E(\theta\mid y)=\frac{a'}{a'+b'},\qquad
    P(\theta>c\mid y)=1-I_c(a',b')
    $$

    - $a'=a+y$, $b'=b+n-y$; mean = numerator $a'$ over total $a'+b'$
    - $I_c$: Beta CDF at $c$ → tail probability = 1 − CDF
    - Report values: $\operatorname{Beta}(16,4)$, mean **0.800**, $P(\theta>0.9\mid y)$ = **0.115**
    - The tail depends on only ~11% of the posterior mass → harder to estimate
    """)
    return


@app.cell
def _(mo):
    bm_a = mo.ui.slider(0.5, 20, step=0.5, value=7, label="Prior $a$", show_value=True)
    bm_b = mo.ui.slider(0.5, 20, step=0.5, value=3, label="Prior $b$", show_value=True)
    bm_n = mo.ui.slider(1, 100, step=1, value=10, label="Votes $n$", show_value=True)
    bm_y = mo.ui.slider(0, 100, step=1, value=9, label="Likes $y$", show_value=True)
    bm_c = mo.ui.slider(0.5, 0.98, step=0.01, value=0.9, label="Threshold $c$", show_value=True)

    q_choice = mo.ui.radio(["Posterior mean", "Tail probability"], value="Tail probability",
                           label="Quantity estimated in the charts below", inline=True)
    return bm_a, bm_b, bm_c, bm_n, bm_y, q_choice


@app.cell
def _(bm_a, bm_b, bm_c, bm_n, bm_y, stats):
    # posterior used by every section below
    Y_OBS = min(bm_y.value, bm_n.value)
    A_POST = bm_a.value + Y_OBS
    B_POST = bm_b.value + bm_n.value - Y_OBS
    C_THR = bm_c.value
    POST = stats.beta(A_POST, B_POST)
    TRUE = {"Posterior mean": POST.mean(), "Tail probability": POST.sf(C_THR)}
    SIGMA = {"Posterior mean": POST.std(), "Tail probability": (POST.sf(C_THR) * POST.cdf(C_THR)) ** 0.5}
    return A_POST, B_POST, C_THR, POST, SIGMA, TRUE, Y_OBS


@app.cell(hide_code=True)
def _(
    A_POST,
    B_POST,
    C_INK,
    C_TAIL,
    C_THR,
    POST,
    TRUE,
    Y_OBS,
    alt,
    bm_a,
    bm_b,
    bm_c,
    bm_n,
    bm_y,
    mo,
    np,
    pl,
    q_choice,
):
    _x = np.linspace(0.001, 0.999, 400)
    _d = pl.DataFrame({"theta": _x, "density": POST.pdf(_x)})
    _chart = (
        alt.Chart(_d).mark_line(color=C_INK, strokeWidth=2).encode(
            x=alt.X("theta:Q", title="θ"), y=alt.Y("density:Q", title="Posterior density"))
        + alt.Chart(_d.filter(pl.col("theta") > C_THR)).mark_area(color=C_TAIL, opacity=0.6).encode(x="theta:Q", y="density:Q")
        + alt.Chart(pl.DataFrame({"m": [TRUE["Posterior mean"]]})).mark_rule(strokeDash=[4, 3], color=C_INK).encode(x="m:Q")
    ).properties(width=400, height=220, title=f"Posterior Beta({A_POST:g}, {B_POST:g})")
    mo.vstack([
        mo.hstack([bm_a, bm_b, bm_c], justify="start", gap=2),
        mo.hstack([bm_n, bm_y], justify="start", gap=2),
        mo.hstack([_chart, mo.md(f"""
    - Data used: **{Y_OBS} / {bm_n.value}** likes
    - Exact mean (dashed): **{TRUE['Posterior mean']:.4f}**
    - Exact $P(\\theta>{C_THR:.2f}\\mid y)$ (shaded): **{TRUE['Tail probability']:.4f}**
    - These are the **ground truth** for all sections below
    - Defaults reproduce the report
    """)], align="center", justify="start", gap=2),
        q_choice
    ])


    return


@app.cell
def _(C_THR):
    def h_of(q):
        return (lambda t: t) if q == "Posterior mean" else (lambda t: (t > C_THR).astype(float))

    return (h_of,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 3. Direct Monte Carlo Sampling

    Draw independently from the posterior itself and average.

    $$
    \hat\mu_h=\frac1S\sum_{s=1}^{S}h\big(\theta^{(s)}\big),
    \qquad
    \operatorname{MCSE}(\hat\mu_h)=\frac{\hat\sigma_h}{\sqrt S}
    $$

    - Law of large numbers → $\hat\mu_h\to\mu_h$
    - CLT → error ≈ normal; numerator $\hat\sigma_h$ = spread of $h(\theta)$, denominator $\sqrt S$
    - For the indicator: $\sigma_h^2=p(1-p)$
    - **Error ∝ $1/\sqrt S$**: half the error needs **4×** the draws
    - Error is estimated from the same draws → no need to know the truth
    - Benchmark method, but needs exact posterior draws (rare outside conjugate models)
    """)
    return


@app.cell
def _(mo):
    dir_S = mo.ui.slider(steps=[100, 250, 500, 1000, 2000, 5000, 10000, 20000], value=5000,
                         label="Draws $S$", show_value=True)
    dir_seed = mo.ui.number(start=0, stop=10_000, value=2026, label="Seed")
    return dir_S, dir_seed


@app.cell(hide_code=True)
def _(
    A_POST,
    B_POST,
    C_DIRECT,
    C_MUT,
    SIGMA,
    TRUE,
    alt,
    dir_S,
    dir_seed,
    h_of,
    mo,
    np,
    pl,
    q_choice,
):
    _rng = np.random.default_rng(int(dir_seed.value))
    _q = q_choice.value
    _hv = h_of(_q)(_rng.beta(A_POST, B_POST, dir_S.value))
    _s = np.arange(1, dir_S.value + 1)
    _run = np.cumsum(_hv) / _s
    _band = 1.96 * SIGMA[_q] / np.sqrt(_s)
    _idx = np.unique(np.round(np.logspace(1, np.log10(dir_S.value), 300)).astype(int)) - 1
    _lo = TRUE[_q] - _band[_idx]
    _hi = TRUE[_q] + _band[_idx]
    if _q == "Tail probability":
        _lo, _hi = np.clip(_lo, 0, 1), np.clip(_hi, 0, 1)
    _d = pl.DataFrame({"s": _s[_idx], "est": _run[_idx], "lo": _lo, "hi": _hi})
    _chart = (
        alt.Chart(_d).mark_area(color=C_MUT, opacity=0.15).encode(
            x=alt.X("s:Q", scale=alt.Scale(type="log"), title="Number of draws (log scale)"), y="lo:Q", y2="hi:Q")
        + alt.Chart(_d).mark_line(color=C_DIRECT, strokeWidth=1.6).encode(
            x="s:Q", y=alt.Y("est:Q", title=f"Running estimate of the {_q.lower()}", scale=alt.Scale(zero=False)))
        + alt.Chart(pl.DataFrame({"t": [TRUE[_q]]})).mark_rule(color=C_MUT, strokeDash=[4, 3]).encode(y="t:Q")
    ).properties(width=440, height=240, title="Running average stays inside the ±1.96·σ/√s funnel")
    _mcse = _hv.std(ddof=1) / np.sqrt(dir_S.value)
    mo.vstack([
        mo.hstack([dir_S, dir_seed], justify="start", gap=2),
        mo.hstack([_chart, mo.md(f"""
    - Estimate: **{_hv.mean():.4f}** (true {TRUE[_q]:.4f})
    - Reported MCSE: **{_mcse:.4f}**
    - Actual error: **{abs(_hv.mean() - TRUE[_q]):.4f}**
    - Grey funnel = ±1.96 × theoretical MCSE
    - Try different seeds: the line wanders, but stays in the funnel ~95% of the time
    """)], align="center", justify="start", gap=2),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 4. Importance Sampling

    Sample from an easy **proposal** $q$, then re-weight towards the posterior.

    $$
    \mu_h=\mathbb E_q\{h(\theta)\,w(\theta)\},\qquad w(\theta)=\frac{p(\theta\mid y)}{q(\theta)}
    $$

    - Weight = posterior density ÷ proposal density
    - **Rule on $q$ (Support condition):** $q$ must be able to reach everywhere $p$ can reach ($q(\theta) > 0$ wherever $p(\theta\mid y) > 0$)
    - Proposal over-samples a region → small weights; under-samples → large weights

    $$
    \hat\mu_h^{\,\mathrm{IS}}=\frac{\sum_s\tilde w_s\,h(\theta^{(s)})}{\sum_s\tilde w_s}
    $$

    - Self-normalised: numerator = weighted sum of $h$, denominator = sum of weights → unknown normalising constant $Z$ cancels
      - $\tilde p(\theta^{(s)}) = p(y\mid\theta^{(s)})\,p(\theta^{(s)}) = Z\,p(\theta^{(s)}\mid y)$: unnormalised posterior at draw $s$ (computable, off by unknown constant $Z$)
      - $w_s = \dfrac{p(\theta^{(s)}\mid y)}{q(\theta^{(s)})}$: exact weight of draw $s$ (unknown because $Z$ is unknown)
      - $\tilde w_s = \dfrac{\tilde p(\theta^{(s)})}{q(\theta^{(s)})} = Z\,w_s$: unnormalised weight of draw $s$ (computable)
      - $w_r, \tilde w_r$: the same weights for draw $r$, where $r = 1,\dots,S$ sums over all draws
      - $\bar w_s$: normalised weight of draw $s$ (all $\bar w_s$ sum to $1$)

    $$
    \bar w_s = \frac{\tilde w_s}{\sum_{r=1}^S \tilde w_r} = \frac{Z\,w_s}{Z\sum_{r=1}^S w_r} = \frac{w_s}{\sum_{r=1}^S w_r},
    \qquad
    \hat\mu_h^{\,\mathrm{IS}} = \sum_{s=1}^S \bar w_s\,h(\theta^{(s)})
    $$

    - MCSE: weighted spread of $h(\theta^{(s)})$ around $\hat\mu_h^{\,\mathrm{IS}}$; reduces to $\approx \hat\sigma_h/\sqrt{S}$ when all weights are equal

    $$
    \operatorname{MCSE}\big(\hat\mu_h^{\,\mathrm{IS}}\big) = \sqrt{\sum_{s=1}^{S} \bar w_s^{\,2}\,\big\{h(\theta^{(s)}) - \hat\mu_h^{\,\mathrm{IS}}\big\}^2}
    $$

    - Kish ESS: $S$ if all weights equal, 1 if one draw has all the weight

    $$
    \operatorname{ESS}_{\mathrm{IS}} = \frac{\left(\sum_s \tilde w_s\right)^2}{\sum_s \tilde w_s^{2}} = \frac{1}{\sum_s \bar w_s^{2}}
    $$

    - **Finite variance** needs heavier tails than the posterior: for $\operatorname{Beta}(a_q,b_q)$, need $a_q<2a'$ and $b_q<2b'$
    - Best proposal depends on the **quantity**: $q^\ast\propto|h(\theta)-\mu_h|\,p(\theta\mid y)$ → for a tail probability, put ~half the draws above $c$
    """)
    return


@app.cell
def _(mo):
    is_preset = mo.ui.dropdown(
        {"Prior Beta(7,3)": (7, 3), "Uniform Beta(1,1)": (1, 1), "Narrow Beta(80,20)": (80, 20),
         "Tail Beta(18,2)": (18, 2), "Custom (use sliders)": None},
        value="Prior Beta(7,3)", label="Proposal",
    )
    is_aq = mo.ui.slider(0.5, 100, step=0.5, value=10, label="Custom $a_q$", show_value=True)
    is_bq = mo.ui.slider(0.5, 40, step=0.5, value=3, label="Custom $b_q$", show_value=True)
    is_S = mo.ui.slider(steps=[500, 1000, 2000, 5000, 10000], value=5000, label="Draws $S$", show_value=True)
    return is_S, is_aq, is_bq, is_preset


@app.cell(hide_code=True)
def _(
    A_POST,
    B_POST,
    C_BAD,
    C_INK,
    C_IS,
    C_THR,
    POST,
    SIGMA,
    TRUE,
    alt,
    h_of,
    is_S,
    is_aq,
    is_bq,
    is_preset,
    md_table,
    mo,
    np,
    pl,
    q_choice,
    snis,
    stats,
):
    _aq, _bq = is_preset.value if is_preset.value is not None else (is_aq.value, is_bq.value)
    _q = q_choice.value
    _rng = np.random.default_rng(2026)
    _R = 300
    _t = _rng.beta(_aq, _bq, size=(_R, is_S.value))
    _est, _se, _ess, _wn = snis(_t, A_POST, B_POST, _aq, _bq, h_of(_q))
    _finite = (_aq < 2 * A_POST) and (_bq < 2 * B_POST)

    _x = np.linspace(0.001, 0.999, 400)
    _dens = pl.concat([
        pl.DataFrame({"theta": _x, "density": POST.pdf(_x), "curve": "Posterior"}),
        pl.DataFrame({"theta": _x, "density": stats.beta.pdf(_x, _aq, _bq), "curve": "Proposal"}),
    ])
    _c1 = (
        alt.Chart(_dens).mark_line(strokeWidth=2).encode(
            x=alt.X("theta:Q", title="θ"),
            y=alt.Y("density:Q", title="Density", scale=alt.Scale(domain=[0, 10], clamp=True)),
            color=alt.Color("curve:N", scale=alt.Scale(domain=["Posterior", "Proposal"], range=[C_INK, C_IS]), title=None),
            strokeDash=alt.condition(alt.datum.curve == "Proposal", alt.value([5, 3]), alt.value([1, 0])))
        + alt.Chart(pl.DataFrame({"c": [C_THR]})).mark_rule(strokeDash=[2, 2], color=C_INK).encode(x="c:Q")
    ).properties(width=300, height=220, title=f"Proposal Beta({_aq:g}, {_bq:g})")

    _w1 = _wn[0] * is_S.value                     # weights of run 1, mean 1
    _cnt, _edges = np.histogram(np.log10(np.maximum(_w1, 1e-8)), bins=50, range=(-6, 3))
    _hist = pl.DataFrame({"lo": _edges[:-1], "hi": _edges[1:], "count": _cnt})
    _c2 = alt.Chart(_hist).mark_rect(color=C_IS if _finite else C_BAD, opacity=0.8).encode(
        x=alt.X("lo:Q", title="log10(weight / mean weight)"), x2="hi:Q", y=alt.Y("count:Q", title="Draws")
    ).properties(width=300, height=220, title=f"Weights in one run · Kish ESS = {_ess[0]:.0f} of {is_S.value}")

    _sd_true = _est.std(ddof=1)
    _sd_direct = SIGMA[_q] / np.sqrt(is_S.value)
    _cover = np.mean(np.abs(_est - TRUE[_q]) <= 1.96 * _se)
    _tbl = pl.DataFrame({
        "Over 300 runs": ["Average estimate", "Actual SD (true MC error)", "Reported MCSE (average)",
                          "Coverage of ±1.96·MCSE", "Relative efficiency vs direct"],
        "Value": [f"{_est.mean():.4f}  (true {TRUE[_q]:.4f})", f"{_sd_true:.4f}", f"{_se.mean():.4f}",
                  f"{100*_cover:.0f}%", f"{(_sd_direct/_sd_true)**2:.2f}"],
    })
    _top = 100 * np.sort(_w1)[::-1][: is_S.value // 100].sum() / _w1.sum()
    mo.vstack([
        mo.hstack([is_preset, is_S], justify="start", gap=2),
        mo.hstack([is_aq, is_bq], justify="start", gap=2),
        mo.hstack([_c1, _c2], justify="start", gap=2),
        mo.callout(mo.md(
            rf"Finite variance ($\int p^2/q\,d\theta < \infty$): need $a_q<{2*A_POST:g}$ and $b_q<{2*B_POST:g}$ "
            rf"(here $a_q={_aq:g}$, $b_q={_bq:g}$) → **{'yes' if _finite else 'NO – true variance is infinite (reported MCSE is still finite, but untrustworthy)'}**. "
            rf"Largest 1% of draws carry **{_top:.0f}%** of the total weight."), kind="success" if _finite else "danger"),
        mo.hstack([md_table(_tbl), mo.md(r"""
    **Try:**

    - *Narrow*: weights look even, but true variance is infinite → simulation MCSE stays finite yet ≪ actual SD, coverage collapses
    - *Uniform*: many wasted draws, small ESS
    - *Tail* + tail probability: shifted near $c=0.9$ (~half the draws above $c$, finite variance) → RelEff > 1, better than direct sampling
    - *Tail* + posterior mean: poor → optimal proposal $q^\ast \propto |h(\theta)-\mu_h|\,p(\theta\mid y)$ depends on the **quantity**
    """)], align="start", justify="start", gap=2),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 5. Markov Chain Monte Carlo

    Build a chain of **dependent** draws whose long-run distribution is the posterior.

    ### 5.1 Transition mechanism (random-walk Metropolis)

    $$
    \theta^\ast=\theta+\varepsilon,\ \ \varepsilon\sim\mathcal N(0,\delta^2),
    \qquad
    \alpha(\theta,\theta^\ast)=\min\left\{1,\ \frac{\tilde p(\theta^\ast)}{\tilde p(\theta)}\right\}
    $$

    - Propose a step of size $\delta$; accept with probability $\alpha$, otherwise stay
    - Ratio: numerator = posterior at the proposal, denominator = posterior at the current value → constant cancels
    - Uphill moves always accepted, downhill moves sometimes

    ### 5.2 Stationary distribution

    $$
    p(\theta\mid y)\,K(\theta,\theta')=p(\theta'\mid y)\,K(\theta',\theta)
    \ \Longrightarrow\
    \int p(\theta\mid y)\,K(\theta,\theta')\,d\theta=p(\theta'\mid y)
    $$

    - $K$: transition kernel (density of moving from $\theta$ to $\theta'$)
    - Detailed balance: flow $\theta\to\theta'$ = flow back → posterior is **stationary**
    - Irreducible + aperiodic → converges from any start; early part discarded as **burn-in**

    ### 5.3 Ergodic averages and their error

    $$
    \bar h_S=\frac1S\sum_{s}h(\theta^{(s)})\to\mu_h,
    \qquad
    \operatorname{Var}(\bar h_S)\approx\frac{\sigma_h^2}{S}\,\tau,
    \qquad
    \tau=1+2\sum_{k\ge1}\rho_k,
    \qquad
    \operatorname{ESS}=\frac{S}{\tau}
    $$

    - Ergodic theorem: chain averages still converge (dependence changes precision, not the limit)
    - $\rho_k$: autocorrelation at lag $k$; $\tau$: integrated autocorrelation time
    - ESS: $S$ correlated draws are worth $S/\tau$ independent ones
    - MCSE must use ESS: $\hat\sigma_h/\sqrt{\text{ESS}}$ — **not** $\hat\sigma_h/\sqrt S$
    """)
    return


@app.cell
def _(mo):
    mc_step = mo.ui.slider(steps=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0], value=0.2,
                           label="Step size $\\delta$", show_value=True)
    mc_S = mo.ui.slider(steps=[1000, 2000, 5000, 10000], value=5000, label="Iterations kept $S$", show_value=True)
    mc_burn = mo.ui.slider(steps=[0, 100, 500, 1000], value=1000, label="Burn-in", show_value=True)
    mc_start = mo.ui.slider(0.01, 0.99, step=0.01, value=0.5, label="Start value", show_value=True)
    mc_seed = mo.ui.number(start=0, stop=10_000, value=2026, label="Seed")
    return mc_S, mc_burn, mc_seed, mc_start, mc_step


@app.cell(hide_code=True)
def _(
    A_POST,
    B_POST,
    C_MCMC,
    C_MUT,
    TRUE,
    alt,
    autocorr,
    geyer_ess,
    h_of,
    mc_S,
    mc_burn,
    mc_seed,
    mc_start,
    mc_step,
    mo,
    np,
    pl,
    q_choice,
    rw_metropolis,
):
    _rng = np.random.default_rng(int(mc_seed.value))
    _ch, _acc = rw_metropolis(A_POST, B_POST, mc_step.value, 1, mc_S.value, mc_burn.value, mc_start.value, _rng)
    _q = q_choice.value
    _th = _ch[0]
    _hv = h_of(_q)(_th)
    _ess = float(geyer_ess(_hv)[0])
    _sd = _hv.std(ddof=1)
    _n_show = min(1000, mc_S.value)
    _tr = pl.DataFrame({"iter": np.arange(_n_show), "theta": _th[:_n_show]})
    _c1 = alt.Chart(_tr).mark_line(color=C_MCMC, strokeWidth=0.8).encode(
        x=alt.X("iter:Q", title="Iteration after burn-in"), y=alt.Y("theta:Q", title="θ", scale=alt.Scale(domain=[0, 1]))
    ).properties(width=340, height=200, title=f"Trace · acceptance {_acc[0]:.2f}")
    _ac = autocorr(_th[None, :], 60)[0]
    _c2 = (
        alt.Chart(pl.DataFrame({"lag": np.arange(61), "rho": _ac})).mark_bar(color=C_MCMC, width=3).encode(
            x=alt.X("lag:Q", title="Lag k"), y=alt.Y("rho:Q", title="Autocorrelation ρ_k", scale=alt.Scale(domain=[-0.2, 1])))
        + alt.Chart(pl.DataFrame({"y": [0]})).mark_rule(color=C_MUT).encode(y="y:Q")
    ).properties(width=260, height=200, title=f"Autocorrelation · τ ≈ {mc_S.value/_ess:.1f}")
    mo.vstack([
        mo.hstack([mc_step, mc_S, mc_burn], justify="start", gap=2),
        mo.hstack([mc_start, mc_seed], justify="start", gap=2),
        mo.hstack([_c1, _c2], justify="start", gap=2),
        mo.md(f"""
    - Estimate: **{_hv.mean():.4f}** (true {TRUE[_q]:.4f}) · ESS = **{_ess:.0f}** of {mc_S.value}
    - Correct MCSE $\\hat\\sigma/\\sqrt{{\\text{{ESS}}}}$ = **{_sd/np.sqrt(_ess):.4f}** · naive $\\hat\\sigma/\\sqrt S$ = {_sd/np.sqrt(mc_S.value):.4f} → naive is **{np.sqrt(mc_S.value/_ess):.1f}×** too small
    - Small δ: acceptance high, but tiny steps → slow wandering, huge τ
    - Large δ: acceptance low → long flat stretches
    - Start at 0.01 with burn-in 0: the first iterations are still climbing toward the posterior
    """),
    ])
    return


@app.cell
def _(A_POST, B_POST, geyer_ess, np, rw_metropolis):
    # efficiency of random-walk Metropolis over a grid of step sizes (independent of the sliders above)
    GRID_STEPS = np.round(np.logspace(np.log10(0.005), np.log10(5), 16), 4)
    _R, _S = 60, 2000
    _rng = np.random.default_rng(1)
    _all, _acc = rw_metropolis(A_POST, B_POST, np.repeat(GRID_STEPS, _R), len(GRID_STEPS) * _R, _S, 500, 0.5, _rng)
    _ess = geyer_ess(_all).reshape(len(GRID_STEPS), _R).mean(1)
    GRID_EFF = _ess / _S
    GRID_ACC = _acc.reshape(len(GRID_STEPS), _R).mean(1)
    return GRID_ACC, GRID_EFF, GRID_STEPS


@app.cell(hide_code=True)
def _(
    C_BAD,
    C_MCMC,
    C_MUT,
    GRID_ACC,
    GRID_EFF,
    GRID_STEPS,
    alt,
    mc_step,
    mo,
    np,
    pl,
):
    _d = pl.concat([
        pl.DataFrame({"step": GRID_STEPS, "value": GRID_EFF, "measure": "ESS / S (efficiency)"}),
        pl.DataFrame({"step": GRID_STEPS, "value": GRID_ACC, "measure": "Acceptance rate"}),
    ])
    _best = GRID_STEPS[int(np.argmax(GRID_EFF))]
    _chart = (
        alt.Chart(_d).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("step:Q", scale=alt.Scale(type="log"), title="Step size δ (log scale)"),
            y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("measure:N", scale=alt.Scale(range=[C_MUT, C_MCMC]), title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["step", "measure", alt.Tooltip("value:Q", format=".3f")])
        + alt.Chart(pl.DataFrame({"step": [mc_step.value]})).mark_rule(color=C_BAD, strokeDash=[4, 3]).encode(x="step:Q")
    ).properties(width=420, height=230, title="Tuning the step size (θ, 60 chains per point)")
    mo.hstack([_chart, mo.md(f"""
    - Efficiency peaks around δ ≈ **{_best:.2g}**
    - Acceptance there ≈ **{GRID_ACC[int(np.argmax(GRID_EFF))]:.2f}** (theory for 1-D: ≈ 0.44)
    - High acceptance ≠ good chain
    - Red line = step chosen above
    """)], align="center", justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 6. Simulation Study: Comparing the Three Methods

    Same posterior, same number of draws, many independent runs.

    $$
    \text{RelEff}=\frac{\operatorname{Var}(\text{direct})}{\operatorname{Var}(\text{method})}
    $$

    - Numerator: variance of direct sampling; denominator: variance of the method → RelEff 0.25 = needs **4×** the draws
    - Actual SD across runs = **true** MC error (truth is known)
    - Compare with the MCSE each method reports from one run
    - Report (1000 runs, S = 5000): direct best for the mean; tail proposal best for the tail (1.13); tuned MCMC ≈ 0.2–0.25; narrow proposal fails
    """)
    return


@app.cell
def _(mo):
    cmp_R = mo.ui.slider(steps=[100, 200, 300, 500], value=200, label="Runs per method", show_value=True)
    cmp_S = mo.ui.slider(steps=[1000, 2000, 5000], value=5000, label="Draws per run $S$", show_value=True)
    return cmp_R, cmp_S


@app.cell
def _(
    A_POST,
    B_POST,
    cmp_R,
    cmp_S,
    geyer_ess,
    h_of,
    mc_step,
    np,
    q_choice,
    rw_metropolis,
    snis,
):
    # every method on the same posterior, R independent runs each
    _rng = np.random.default_rng(2026)
    _R, _S = cmp_R.value, cmp_S.value
    _h = h_of(q_choice.value)
    CMP = {}
    _d = _h(_rng.beta(A_POST, B_POST, size=(_R, _S)))
    CMP["Direct sampling"] = (_d.mean(1), _d.std(1, ddof=1) / np.sqrt(_S), np.full(_R, _S))
    for _name, (_aq, _bq) in {"IS: Prior Beta(7,3)": (7, 3), "IS: Uniform Beta(1,1)": (1, 1),
                               "IS: Narrow Beta(80,20)": (80, 20), "IS: Tail Beta(18,2)": (18, 2)}.items():
        _e, _se, _ess, _ = snis(_rng.beta(_aq, _bq, size=(_R, _S)), A_POST, B_POST, _aq, _bq, _h)
        CMP[_name] = (_e, _se, _ess)
    for _step in sorted({0.02, float(mc_step.value)}):
        _ch, _ = rw_metropolis(A_POST, B_POST, _step, _R, _S, 1000, 0.5, _rng)
        _hv = _h(_ch)
        _ess = geyer_ess(_hv)
        CMP[f"MCMC: step {_step:g}"] = (_hv.mean(1), _hv.std(1, ddof=1) / np.sqrt(_ess), _ess)
    return (CMP,)


@app.cell(hide_code=True)
def _(
    CMP,
    C_BAD,
    C_DIRECT,
    C_IS,
    C_MCMC,
    C_TAIL,
    TRUE,
    alt,
    cmp_R,
    cmp_S,
    np,
    pl,
    q_choice,
):
    _q = q_choice.value
    _vd = CMP["Direct sampling"][0].var(ddof=1)
    _rows = []
    for _name, (_e, _se, _ess) in CMP.items():
        _rows.append((_name, round(float(_ess.mean())), round(1e3 * float(_e.std(ddof=1)), 2),
                      round(1e3 * float(_se.mean()), 2), f"{100*np.mean(np.abs(_e - TRUE[_q]) <= 1.96 * _se):.0f}%",
                      f"{_vd / _e.var(ddof=1):.2f}" if _vd / _e.var(ddof=1) >= 0.01 else "<0.01"))
    cmp_tbl = pl.DataFrame(_rows, schema=["Method", "ESS", "Actual SD ×10³", "Reported MCSE ×10³", "Coverage", "RelEff"],
                        orient="row")
    _col = {"Direct sampling": C_DIRECT, "IS: Prior Beta(7,3)": C_IS, "IS: Uniform Beta(1,1)": "#6250d6",
            "IS: Narrow Beta(80,20)": C_BAD, "IS: Tail Beta(18,2)": C_TAIL, "MCMC: step 0.02": "#e87ba4"}
    _pts = []
    for _name, (_e, _se, _ess) in CMP.items():
        _pts += [(_name, float(v)) for v in _e]
    _df = pl.DataFrame(_pts, schema=["method", "estimate"], orient="row")
    _names = list(CMP.keys())
    cmp_chart = (
        alt.Chart(_df).mark_boxplot(size=18, extent=1.5, outliers={"size": 6}).encode(
            y=alt.Y("method:N", sort=_names, title=None),
            x=alt.X("estimate:Q", title=f"Estimates of the {_q.lower()} across runs", scale=alt.Scale(zero=False)),
            color=alt.Color("method:N", sort=_names, legend=None,
                            scale=alt.Scale(domain=_names, range=[_col.get(n, C_MCMC) for n in _names])))
        + alt.Chart(pl.DataFrame({"t": [TRUE[_q]]})).mark_rule(color=C_DIRECT, strokeDash=[4, 3]).encode(x="t:Q")
    ).properties(width=520, height=260, title=f"Spread of {cmp_R.value} estimates per method (S = {cmp_S.value}); dashed = truth")
    return cmp_chart, cmp_tbl


@app.cell(hide_code=True)
def _(cmp_R, cmp_S, cmp_chart, cmp_tbl, md_table, mo):
    mo.vstack([
        mo.hstack([cmp_R, cmp_S], justify="start", gap=2),
        cmp_chart,
        md_table(cmp_tbl),
        mo.md("""
    - Narrower box = more precise method
    - Reported MCSE ≈ actual SD → the error bar can be trusted (except the narrow proposal)
    - MCMC RelEff ≈ ESS / S
    - Change the quantity at the top, or the MCMC step in Section 5, and the study reruns
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Error versus number of draws

    - All methods: error falls like $1/\sqrt S$ (parallel lines on log–log axes)
    - Methods differ by a **constant factor** (their efficiency), not by the rate
    - Report: tuned MCMC needs ~4× the draws of direct sampling, δ = 0.02 more than 30×
    """)
    return


@app.cell
def _(A_POST, B_POST, TRUE, h_of, mc_step, np, q_choice, rw_metropolis, snis):
    S_GRID = [250, 500, 1000, 2000, 4000, 8000]
    _rng = np.random.default_rng(7)
    _R, _Smax = 200, S_GRID[-1]
    _q = q_choice.value
    _h = h_of(_q)
    CONV = {}
    _d = _h(_rng.beta(A_POST, B_POST, size=(_R, _Smax)))
    CONV["Direct sampling"] = [float(np.sqrt(np.mean((_d[:, :s].mean(1) - TRUE[_q]) ** 2))) for s in S_GRID]
    for _name, (_aq, _bq) in {"IS: Prior Beta(7,3)": (7, 3), "IS: Tail Beta(18,2)": (18, 2)}.items():
        _t = _rng.beta(_aq, _bq, size=(_R, _Smax))
        CONV[_name] = [float(np.sqrt(np.mean((snis(_t[:, :s], A_POST, B_POST, _aq, _bq, _h)[0] - TRUE[_q]) ** 2)))
                       for s in S_GRID]
    for _step in sorted({0.02, float(mc_step.value)}):
        _ch, _ = rw_metropolis(A_POST, B_POST, _step, _R, _Smax, 1000, 0.5, _rng)
        _hv = _h(_ch)
        CONV[f"MCMC: step {_step:g}"] = [float(np.sqrt(np.mean((_hv[:, :s].mean(1) - TRUE[_q]) ** 2))) for s in S_GRID]
    return CONV, S_GRID


@app.cell(hide_code=True)
def _(
    CONV,
    C_DIRECT,
    C_IS,
    C_MCMC,
    C_MUT,
    C_TAIL,
    SIGMA,
    S_GRID,
    alt,
    np,
    pl,
    q_choice,
):
    _rows = [(n, s, v) for n, vals in CONV.items() for s, v in zip(S_GRID, vals)]
    _rows += [("Theory √(σ²/S)", s, float(SIGMA[q_choice.value] / np.sqrt(s))) for s in S_GRID]
    _df = pl.DataFrame(_rows, schema=["method", "S", "rmse"], orient="row")
    _names = list(CONV.keys()) + ["Theory √(σ²/S)"]
    _cols = [C_DIRECT, C_IS, C_TAIL] + ["#eb6834" if "0.02" in n else C_MCMC for n in list(CONV)[3:]] + [C_MUT]
    _chart = alt.Chart(_df).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("S:Q", scale=alt.Scale(type="log"), title="Number of draws S (log scale)"),
        y=alt.Y("rmse:Q", scale=alt.Scale(type="log"), title="RMSE (log scale)"),
        color=alt.Color("method:N", sort=_names, scale=alt.Scale(domain=_names, range=_cols), title=None),
        strokeDash=alt.condition(alt.datum.method == "Theory √(σ²/S)", alt.value([2, 2]), alt.value([1, 0])),
        tooltip=["method", "S", alt.Tooltip("rmse:Q", format=".5f")],
    ).properties(width=480, height=280, title=f"Monte Carlo error of the {q_choice.value.lower()} (200 runs per point)")
    _chart
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How many draws are needed?

    $$
    S\ \approx\ \frac{\sigma_h^2}{\varepsilon^2}\cdot\frac{1}{\text{RelEff}}
    $$

    - $\varepsilon$: target MCSE; numerator $\sigma_h^2$ = variance of $h(\theta)$; $1/\text{RelEff}$ = $\tau$ for MCMC
    - Each extra correct decimal place → **100×** more draws
    - Improving efficiency is often worth more than running longer
    """)
    return


@app.cell
def _(mo):
    eps = mo.ui.slider(steps=[0.0005, 0.001, 0.002, 0.005, 0.01], value=0.001, label="Target MCSE $\\varepsilon$",
                       show_value=True)
    return (eps,)


@app.cell(hide_code=True)
def _(CMP, SIGMA, eps, md_table, mo, pl, q_choice):
    _vd = CMP["Direct sampling"][0].var(ddof=1)
    _base = SIGMA[q_choice.value] ** 2 / eps.value**2
    _rows = []
    for _name, (_e, _se, _ess) in CMP.items():
        _rel = _vd / _e.var(ddof=1)
        _rows.append((_name, f"{_rel:.2f}", f"{_base / _rel:,.0f}"))
    _tbl = pl.DataFrame(_rows, schema=["Method", "RelEff", "Draws needed"], orient="row")
    mo.vstack([eps, md_table(_tbl),
               mo.md(f"Direct sampling baseline: σ²/ε² = **{_base:,.0f}** draws for the {q_choice.value.lower()}. "
                     "RelEff comes from the simulation study above.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 7. Discussion and Limitations

    - **Direct sampling**: most precise for typical quantities, reliable error bars — but needs exact posterior draws
    - **Importance sampling**: can beat direct sampling with a quantity-specific proposal; fails silently with light-tailed proposals
    - **MCMC**: most general (only needs $\tilde p$ and local moves), but autocorrelation lowers ESS; must be tuned
    - Always report MCSE; for MCMC it must use ESS
    - Inspect weights (small ESS, dominant weights = warning)
    - High acceptance rate is **not** a sign of a good chain
    - Limits: 1-D smooth posterior favours all methods; high dimensions → weight degeneracy, need multiple chains and $\hat R$; cost per draw ignored

    ---
    ## 8. Conclusion

    - All three methods converge at the same $1/\sqrt S$ rate
    - Their precision differs by a constant factor, summarised by the **effective sample size**
    - Direct sampling = benchmark; IS = only as good as its proposal; MCMC = general but autocorrelated
    - A Monte Carlo estimate is incomplete without an honest Monte Carlo standard error
    """)
    return


if __name__ == "__main__":
    app.run()
