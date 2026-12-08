# Rate annealing: reference check

Checked 2026-12-01/02 for [RATE_ANNEALING.md](RATE_ANNEALING.md) and
[RATE_ANNEALING_GAUSSIAN.md](RATE_ANNEALING_GAUSSIAN.md). BibTeX: [rate_annealing.bib](rate_annealing.bib).
Each entry was checked against the arXiv abstract page, the publisher record (Crossref, PMLR, NeurIPS
proceedings, ACL Anthology, AAAI) and the paper text. Section and equation numbers are from the version named.

**Verdicts:** **Verified** = the claim matches the paper. **Corrected** = we had it wrong or too loose, and the
correct statement follows.

**Conventions used below.**
- $B$ is the number of codes in a batch.
- $u_i$ is code $i$.
- $\sigma^2$ is the variance of the Gaussian noise the estimator imagines on each code.

## Summary of corrections

1. **Kolchinsky & Tracey 2017.** The *published* Entropy version gets the MI bounds of Section V wrong. Cite arXiv
   v4 (Eqs. 17–18) for them. Our $B(8\sigma^2)\le I\le B(2\sigma^2)$ is right only if:
   - $B(s)=-\frac1B\sum_i\log\frac1B\sum_j e^{-\lVert u_i-u_j\rVert^2/s}$, **with $j=i$ included**;
   - $I$ is the MI of the batch's own $B$-point distribution (so it is ≤ $\log B$), not the population MI.

   Our leave-one-out $\hat I_\sigma$ (no $j=i$ term, divided by $B-1$, no sampled noise) is **neither** of their
   bounds. Neither K&T nor Poole et al. gives a bound guarantee for it.
2. **Poole et al. 2019.** The name "L1Out" is not theirs: Cheng et al. 2020 (CLUB) coined it. Their bound (Eq. 13)
   needs:
   - samples $z_i\sim q(\cdot\mid h_i)$;
   - i.i.d. anchors.

   Anchors drawn from the same episode break the i.i.d. condition. Poole et al. report that the bound has "large bias
   and variance when the batch size is too small". CLUB adds that it is numerically unstable when minimised.
3. **Active dimensions (Burda et al. 2016).** Burda's statistic is $A_u=\mathrm{Cov}_x\big(\mathbb E_{q(u\mid x)}[u]\big)>10^{-2}$,
   the variance across inputs of a unit's posterior mean. It is **not** "average KL to $\mathcal N(0,1)$ > 0.01 nats".
   - The KL version also counts prior mismatch that carries no information.
   - In M1-G, the variance head starts with bias −8, i.e. $\log\sigma^2=-8$, so $\sigma\approx0.018$. Then every
     dimension has KL to $\mathcal N(0,1)$ of about 3.5 nats, so the KL version would count all 512 dimensions as
     active.
4. **VIB identity.** The exact equality $R^{\mathrm{KL}}=I+\mathrm{KL}(\bar q\Vert p)$ is Hoffman & Johnson 2016,
   Eq. 12. Alemi et al. 2017 give only the inequality (Eq. 14). In both, $I$ is the MI between the data index $n$ and
   $z$.
5. **Bowman et al. 2016 is misdescribed.** The Gaussian doc says the textbook cure works when the decoder needs the
   latent, "e.g. text VAEs". In Bowman's text VAE the LSTM decoder does **not** need $z$. KL annealing alone was not
   enough there: "without both word dropout and cost annealing" the KL went to zero. Bowman also never uses the term
   "posterior collapse"; that term is later.
6. **"We start from a sufficient memory, not from scratch" is weaker than stated.**
   - Sønderby et al. warm-up starts as "a standard deterministic auto-encoder".
   - Bowman et al. call annealing going "from a vanilla autoencoder to a VAE".
   - Fu et al.'s later cycles restart from an already-informative $z$.

   What is really different in our setup: the decoder sees future frames, so a $\beta=0$ phase alone does not make $z$
   informative.
7. **Rose 1998.** $F=D-TH$ (Eq. 4) uses $H=H(X,Y)$, which equals $H(Y\mid X)$ after dropping the constant
   $H(X)$: how random the *assignment of a code to an input* is. That is **not** $H(h\mid z)$. The form
   $D+T\,I(X;Y)$ is Rose's *mass-constrained* DA and its rate–distortion link (Sec. II-A.3, Eq. 25; Sec. IV,
   Eq. 76). Rose also has $T\ge0$ only, so our negative "temperature" has no counterpart there.
8. **Interactive Training** does not set loss weights. A human or an LLM agent changes optimiser hyperparameters
   (learning rate, gradient clipping), data and checkpoints during training. LossAgent and DLC do set loss weights
   with an LLM.
9. **Year of Wu et al., "Learnability".** The UAI version is PMLR 115, published 2020; PMLR's BibTeX says 2020.
   "2019" is right for the Entropy version (21(10):924), which is the same paper.
10. **Sign convention of β.** Wu et al. 2019 and Wu & Fischer 2020 write $I(X;Z)-\beta I(Y;Z)$, so β weights
    *prediction*. Our $T$ corresponds to about $1/\beta$: their "β below β₀ ⇒ trivial" is our "T above ≈ 1/β₀ ⇒
    collapse".

**Worth adding.** Rezende & Viola 2018, Sec. 3.2, already study phase transitions in β-VAEs.
- The order parameter is the reconstruction error $u(\beta)$.
- Critical $\beta_c$ are found where the curvature $|\partial^2u/\partial\beta^2|$ is high.
- Each transition is a merge of neighbouring data clusters.

This is the closest precedent for our heat-capacity / phase-diagram reading. Alemi et al. 2018 also call their
rate–distortion figure a "phase diagram".

---

## Entries

### 1. `kolchinsky2017mixture`
Kolchinsky, A. & Tracey, B. D. (2017). Estimating Mixture Entropy with Pairwise Distances. *Entropy* 19(7):361,
doi:10.3390/e19070361; arXiv:1706.02419 (v4, 22 Aug 2018). There is a published correction: *Entropy* 19(11):588,
doi:10.3390/e19110588.

- **Pairwise-distance estimators of mixture entropy → Verified.** $\hat H_D=H(X\mid C)-\sum_i c_i\ln\sum_j c_j e^{-D(p_i\Vert p_j)}$
  (Sec. III-A, Eq. 6).
- **KL gives an upper bound, Bhattacharyya a lower bound → Verified, with one refinement.**
  - Any Chernoff α-divergence with α ∈ [0,1] gives a lower bound (Sec. III-B, Eq. 11).
  - Bhattacharyya (α = ½, Eq. 12) is the tightest lower bound when the components are symmetric and from a location
    family, for example Gaussians with equal covariance.
  - KL gives the upper bound (Sec. III-C, Eq. 13).
- **MI bounds, "B(8σ²) ≤ I ≤ B(2σ²)" → Corrected / made precise.**
  - arXiv v4, Sec. V, Eqs. 17–18:
    $-\sum_i c_i\ln\sum_j c_j e^{-C_\alpha(q_i\Vert q_j)}+H(X\mid C)-H(X\mid U)\ \le\ MI(X;U)\ \le\ -\sum_i c_i\ln\sum_j c_j e^{-\mathrm{KL}(q_i\Vert q_j)}+H(X\mid C)-H(X\mid U)$.
    The $q_i$ are the *output* components, after the channel.
  - The published Entropy version states this wrongly. The arXiv v4 author's note says so; the paper's
    "Additive White Noise Gaussian channel" example is in the same section.
  - For $U$ uniform on $B$ codes and noise $\mathcal N(0,\sigma^2I)$, the extra term is zero.
  - With equal covariances, Eq. 16 gives $\mathrm{KL}=\lVert\Delta\rVert^2/2\sigma^2$ and Eq. 15 at α = ½ gives
    $\mathrm{BD}=\lVert\Delta\rVert^2/8\sigma^2$. Here $\Delta=u_i-u_j$ is the difference between two codes.
  - Result: $B(8\sigma^2)\le I\le B(2\sigma^2)$, with $B(s)=-\frac1B\sum_i\ln\frac1B\sum_j e^{-\lVert u_i-u_j\rVert^2/s}$
    and $j=i$ **included**.
  - This is our derivation; the paper does not print it.
  - $I$ is the MI between the batch index and the noisy code, so it is ≤ $\ln B$.
  - The bounds become tight when the components are fully overlapping or form well-separated clusters (Sec. III-D).
- **Our leave-one-out $\hat I_\sigma$ is not covered.** With $j\ne i$, $1/(B-1)$ and no sampled noise, it is not a
  bound proved in this paper.

### 2. `kolchinsky2019nonlinear`
Kolchinsky, A., Tracey, B. D. & Wolpert, D. H. (2019). Nonlinear Information Bottleneck. *Entropy* 21(12):1181,
doi:10.3390/e21121181; arXiv:1705.02436.

- **Noisy bottleneck + pairwise-KL upper bound on I(X;M), on a minibatch → Verified.**
  - The bottleneck is $M=f_\theta(X)+Z$ with Gaussian $Z$ (Eq. 9). In the experiments $\Sigma=\sigma^2I$ and σ² is
    trainable.
  - The rate is $\hat I_\theta=-\frac1N\sum_i\log\frac1N\sum_j e^{-D_{\mathrm{KL}}(\cdot)}$ (Eq. 10;
    homoscedastic form Eq. 16). The $j=i$ term is included.
  - $X$ is the *empirical* training distribution (Eq. 8). The rate is computed on minibatches. The authors warn that
    minibatches "should not be too small when d is large", because the estimator behaves like a kernel density
    estimate.
- **Detail:** the main text optimises the squared-IB objective $\mathbb E\log P_\phi(Y\mid M)-\beta\hat I^2$
  (Eq. 13), not the plain IB Lagrangian (Eq. 12).

### 3. `poole2019variational`
Poole, B., Ozair, S., van den Oord, A., Alemi, A. A. & Tucker, G. (2019). On Variational Bounds of Mutual
Information. *ICML*, PMLR 97:5171–5180; arXiv:1905.06922.

- **Leave-one-out upper bound → Verified, with conditions.**
  - The bound is Sec. 2.5 ("Structured bounds with tractable encoders"), paragraph "Leave one out upper bound",
    Eq. 13: $I(X;Y)\le\mathbb E\big[\frac1K\sum_i\log\frac{p(y_i\mid x_i)}{\frac1{K-1}\sum_{j\ne i}p(y_i\mid x_j)}\big]$,
    with "the expectation over $\prod_i p(x_i,y_i)$".
  - It is stated as an upper bound: the variational upper bound of Eq. 1 with $q_i(y)$ set to the mixture over the
    other batch elements.
  - It requires a known encoder $p(y\mid x)$.
  - $y_i$ must be **sampled** from the encoder.
  - The $K$ pairs must be i.i.d.
  - The same expression *with* $j=i$ in the denominator is a **lower** bound (InfoNCE with a known conditional,
    Eq. 12). "The only difference between these bounds is whether $p(y_i\mid x_i)$ is included in the denominator."
- **Variance → Verified.** Sec. 3, "Bias-variance tradeoff for optimal critics" (Fig. 3): "the leave one out upper
  bound (Eq. 13) has large bias and variance when the batch size is too small." InfoNCE is capped at log K; Eq. 13
  has no such cap.
- **Name → Corrected.** Poole et al. say "leave one out upper bound". The label "L1Out" comes from Cheng et al. 2020
  (`cheng2020club`, Eq. 7). Cheng et al. add that "L1Out suffers from numerical instability when applied to
  real-world MI minimization problems".

### 4. `alemi2017vib`
Alemi, A. A., Fischer, I., Dillon, J. V. & Murphy, K. (2017). Deep Variational Information Bottleneck. *ICLR*;
arXiv:1612.00410.

- **$\mathbb E_x\mathrm{KL}(q(z\mid x)\Vert r(z))\ge I(X;Z)$ → Verified.** Sec. 3, Eq. 14. VIB writes the encoder as
  $p(z\mid x)$; the bound holds for any $r(z)$. The gap is the dropped term $\mathrm{KL}(p(z)\Vert r(z))$. The
  objective with $r=\mathcal N(0,I)$ is Eq. 17.
- **Note:** VIB writes the IB objective as $I(Z,Y)-\beta I(Z,X)$, with β on compression. That is the opposite
  convention to Tishby and to Wu et al.
- **Attribution in the Gaussian doc:** it states the *equality* $R^{\mathrm{KL}}=I+\mathrm{KL}(\bar q\Vert\mathcal N)$.
  Cite Hoffman & Johnson (entry 5) for the equality.

### 5. `hoffman2016elbo`
Hoffman, M. D. & Johnson, M. J. (2016). ELBO surgery: yet another way to carve up the variational evidence lower
bound. *NIPS 2016 Workshop on Advances in Approximate Bayesian Inference.* No arXiv version. The original
approximateinference.org URL is now a spam page; the bib entry points to a Wayback copy.

- **Average KL to the prior = I + KL(aggregate posterior ‖ prior) → Verified, with a precise wording.**
  - Eqs. 11–12: $\frac1N\sum_n\mathrm{KL}(q(z_n\mid x_n)\Vert p(z_n))=\mathrm{KL}(q(z)\Vert p(z))+I_{q(n,z)}[n,z]$.
  - The MI is the "index-code mutual information" between the training-point index $n$ (uniform on $1..N$) and $z$.
  - $q(z)$ is the "average encoding distribution" $q^{\mathrm{avg}}$ (Eq. 8). The name "aggregate posterior" is
    from Makhzani et al., via Chen et al. 2018.
  - Eq. 18: $0\le I\le\log N$.

### 6. `chen2018isolating`
Chen, R. T. Q., Li, X., Grosse, R. & Duvenaud, D. (2018). Isolating Sources of Disentanglement in Variational
Autoencoders. *NeurIPS* 31; arXiv:1802.04942.

- **Decomposition (Eq. 2) → Verified.** Sec. 3: $\mathbb E_{p(n)}\mathrm{KL}(q(z\mid n)\Vert p(z))=$
  - index-code MI, $\mathrm{KL}(q(z,n)\Vert q(z)p(n))$,
  - plus total correlation, $\mathrm{KL}(q(z)\Vert\prod_j q(z_j))$,
  - plus dimension-wise KL, $\sum_j\mathrm{KL}(q(z_j)\Vert p(z_j))$.

  It assumes a factorised prior. The numbering is the same in the NeurIPS PDF and arXiv v5.
- **Minibatch weighted sampling (Eq. 3) is biased → Verified.** Sec. 3.1: "This minibatch estimator is biased, since
  its expectation is a lower bound" (footnote 3; App. C.1). Minibatch stratified sampling (App. C.2) is unbiased for
  $q(z)$, but $\log$ of it is still biased (Jensen).

### 7. `bowman2016generating`
Bowman, S. R., Vilnis, L., Vinyals, O., Dai, A. M., Jozefowicz, R. & Bengio, S. (2016). Generating Sentences from a
Continuous Space. *CoNLL* (20th SIGNLL), pp. 10–21, doi:10.18653/v1/K16-1002; arXiv:1511.06349.

- **KL cost annealing 0→1 and word dropout → Verified.**
  - Sec. 3.1, "Optimization challenges".
  - Annealing: "At the start of training, we set that weight to zero … We increase this weight until it reaches 1."
    Fig. 2 uses "a typical sigmoid annealing schedule". The rate of increase is a tuned hyperparameter.
  - Word dropout: replace a fraction of the decoder's conditioning words with UNK, with keep rate $k$.
  - The failure they fix is that runs "set $q(z\mid x)$ equal to the prior $p(z)$, bringing the KL divergence term …
    to zero".
- **Corrected.** The words "posterior collapse" are not in the paper.
- **Corrected.** Our "the textbook cure works when the decoder needs the latent (e.g. text VAEs)" is backwards.
  - Their LSTM decoder can do without $z$: the model is then "essentially behaving as an RNNLM".
  - "Training a VAE … without both word dropout and cost annealing reliably results in … zero KL divergence"
    (Sec. 4).
  - Text VAEs are the classic case of a decoder that does *not* need the latent.

### 8. `sonderby2016ladder`
Sønderby, C. K., Raiko, T., Maaløe, L., Sønderby, S. K. & Winther, O. (2016). Ladder Variational Autoencoders.
*NIPS* 29; arXiv:1602.02282.

- **KL warm-up from 0 to 1 → Verified.** Sec. 2.3, Eq. 20 (the same in the NIPS PDF): "β is increased linearly from 0
  to 1 during the first $N_t$ epochs". The paper credits Raiko et al. 2007 and Bowman et al.
- **Note.** Training starts "using the reconstruction error only (corresponding to training a standard deterministic
  auto-encoder)". So "start from an informative code, then add the rate" is part of warm-up itself.
- **Related.** Fig. 4 measures unit activity by per-unit KL ("Low KL corresponds to an inactive unit"), with no
  threshold. If we keep a KL-based activity count, cite this, not Burda.

### 9. `fu2019cyclical`
Fu, H., Li, C., Liu, X., Gao, J., Celikyilmaz, A. & Carin, L. (2019). Cyclical Annealing Schedule: A Simple Approach
to Mitigating KL Vanishing. *NAACL-HLT*, pp. 240–250, doi:10.18653/v1/N19-1021; arXiv:1903.10145.

- **Verified (bibliography).**
- **Content.** Eqs. 6–7: β rises from 0 to 1 over a fraction R of each of M cycles, then stays at 1. Defaults: M = 4,
  R = 0.5. The paper calls the problem "KL vanishing".
- **Relevance.** Cycles after the first restart from a model whose $z$ is already informative.

### 10. `burda2016iwae`
Burda, Y., Grosse, R. & Salakhutdinov, R. (2016). Importance Weighted Autoencoders. *ICLR 2016*; arXiv:1509.00519.
The arXiv comment says "Submitted to ICLR 2015"; that is an error.

- **Active units, $A_u=\mathrm{Cov}_x(\mathbb E_{u\sim q(u\mid x)}[u])>10^{-2}$ → Verified.** Sec. 5.2. App. C shows
  that $\log A_u$ has two well-separated modes.
- **Corrected in RATE_ANNEALING_GAUSSIAN.md §2/§5.**
  - The doc defines activity as average KL to $\mathcal N(0,1)$ above 0.01 nats and cites Burda for it. That is not
    Burda's statistic.
  - Per dimension, average KL = information + prior mismatch (Hoffman & Johnson, applied to one dimension). So the KL
    version counts uninformative dimensions whose posterior differs from $\mathcal N(0,1)$.
  - In M1-G, which has no prior term and starts at σ ≈ 0.018, that is every dimension.
  - Use $A_u$ on $\mu$, or a per-dimension $\hat I$.

### 11. `wu2020learnability` / `wu2019learnability`
Wu, T., Fischer, I., Chuang, I. L. & Tegmark, M. Learnability for the Information Bottleneck. *UAI 2019*, PMLR
115:1050–1060 (volume published 2020). Also *Entropy* 21(10):924 (2019), doi:10.3390/e21100924; arXiv:1907.07331.

- **Critical β below which the trivial representation is optimal → Verified.**
  - The objective is $IB_\beta=I(X;Z)-\beta I(Y;Z)$ (Eq. 1).
  - Definition 1 defines learnability. Theorem 2 makes the learnable set monotone in β, so it is $(\beta_0,\infty)$.
  - Below $\beta_0$, the trivial $p(z\mid x)=p(z)$ is a global minimum. The abstract calls the switch "a sharp phase
    transition".
  - $\beta\le1$ is never learnable.
  - Eq. 7: $1/\beta_0$ equals the hypercontractivity coefficient, which is ≥ $\rho_m^2(X;Y)$, the squared maximal
    correlation.
- **Note.** This paper covers only the *first* transition (trivial ↔ learnable). β multiplies $I(Y;Z)$, so in our
  notation $T\approx1/\beta$.

### 12. `wu2020phase`
Wu, T. & Fischer, I. (2020). Phase Transitions for the Information Bottleneck in Representation Learning. *ICLR
2020*; arXiv:2001.01878.

- **Discrete phase transitions in β where new classes become learnable → Verified.**
  - The abstract describes "sudden jumps of dI(Y;Z)/dβ and prediction accuracy … with increasing β".
  - A transition is defined as "a qualitative change of the IB loss landscape" (Definition 3).
  - Transitions "correspond to the onset of learning new classes".
  - Theorem 1 gives the condition. Each transition picks up the component of maximal nonlinear correlation with Y
    that is orthogonal to what is already learned.
  - The experiments use categorical data, MNIST and CIFAR10 with class-conditional label noise.

### 13. `rose1998deterministic`
Rose, K. (1998). Deterministic Annealing for Clustering, Compression, Classification, Regression, and Related
Optimization Problems. *Proc. IEEE* 86(11):2210–2239, doi:10.1109/5.726788.

- **$F=D-T\cdot H$ → Verified as an equation; Corrected as to which entropy.**
  - Eq. 4 (p. 2213) uses $H=H(X,Y)$ (Eq. 3), the joint entropy of the random assignment of codes to inputs.
  - Dropping the constant $H(X)$ leaves $H(Y\mid X)$ (Eq. 5): how random the code is *given* the input.
  - Our doc's $\mathcal H(h\mid z)$ is our own rewrite of $D+T\,I(h;z)$. It is not Rose's $H$.
  - $D+T\,I$ matches Rose's mass-constrained DA (Sec. II-A.3, Eqs. 23–34; the optimal masses are $p(y)$, Eq. 34) and
    the rate–distortion connection (Sec. IV, Eqs. 74–76: computing the RD curve "is equivalent to a process of
    annealing").
  - $T\ge0$ throughout Rose; our negative "temperature" has no counterpart there.
- **Clusters split at critical temperatures as T is lowered → Verified.**
  - Sec. II-A.2, "Statistical Physics Analogy"; Theorem 1 (p. 2216).
  - For squared error, a cluster splits at $T_c=2\lambda_{\max}$. Here $\lambda_{\max}$ is the largest eigenvalue of
    $C_{x\mid y}$, the cluster's posterior covariance (Eqs. 18, 22).
  - Fig. 2 is labelled "Phase diagram": the number of effective clusters for each range of β.
  - Our heating direction gives merges, not splits.

### 14. `rezende2018taming`
Rezende, D. J. & Viola, F. (2018). Taming VAEs. arXiv:1810.00597. arXiv only.

- **GECO: constrained optimisation, multiplier updated from a moving average of the constraint → Verified.**
  - Sec. 3.4 and Algorithm 1. The Lagrangian (Eq. 2) is $\mathbb E\,\mathrm{KL}+\lambda^\top\mathbb E[C]$, with
    constraint $\mathbb E[C]\le0$, for example $C=\lVert x-g(z)\rVert^2-\kappa^2$.
  - The constraint average is $C_{ma}^t=\alpha C_{ma}^{t-1}+(1-\alpha)\hat C^t$.
  - The gradient passes through $C^t=\hat C^t+\mathrm{sg}(C_{ma}^t-\hat C^t)$, where sg (stop-gradient) blocks the
    gradient through its argument.
  - The multiplier update is $\lambda^t\leftarrow\lambda^{t-1}\exp(\propto C^t)$. They use α = 0.99.
- **Note.** GECO puts λ on the *distortion* constraint ($\lambda=1/\beta$, Sec. 3.2). Our §4.3 puts λ on the rate and
  uses $\exp(\eta(\kappa-\bar D))$. That is the same controller with reciprocal λ, so "GECO-style" is fair.
- **Add.** Sec. 3.2 already treats β-VAE phase transitions, as described under "Worth adding" above.

### 15. `wang2020uniformity`
Wang, T. & Isola, P. (2020). Understanding Contrastive Representation Learning through Alignment and Uniformity on
the Hypersphere. *ICML*, PMLR 119:9929–9939; arXiv:2005.10242.

- **$\mathcal L_{\mathrm{uniform}}=\log\mathbb E\,e^{-t\lVert u-v\rVert^2}$ with $t=2$ → Verified.**
  - Defined in Sec. 4.1.2 for any $t>0$.
  - $t=2$ is the default in their PyTorch code (Fig. 6, `lunif(x, t=2)`, which uses `torch.pdist`, i.e. pairs
    $i<j$) and in the experiments.
  - $t=1/(2\sigma^2)$, so $t=2$ ⇔ σ = ½, as our doc says.

### 16. `tishby1999ib`
Tishby, N., Pereira, F. C. & Bialek, W. (1999). The Information Bottleneck Method. *Proc. 37th Annual Allerton
Conference on Communication, Control and Computing*, pp. 368–377; arXiv:physics/0004057 (posted Apr 2000, dated
30 Sep 1999).

- **Verified (bibliography).** The functional is $\mathcal L=I(\tilde X;X)-\beta I(\tilde X;Y)$.

### 17. `alemi2018broken`
Alemi, A. A., Poole, B., Fischer, I., Dillon, J. V., Saurous, R. A. & Murphy, K. (2018). Fixing a Broken ELBO.
*ICML*, PMLR 80:159–168; arXiv:1711.00464.

- **Rate–distortion plane for VAEs → Verified.**
  - Sec. 2: $H-D\le I_e(X;Z)\le R$ (Eq. 2).
  - $D=-\mathbb E\log d(x\mid z)$, the reconstruction negative log-likelihood (Eq. 4).
  - $R=\mathbb E\,\mathrm{KL}(e(z\mid x)\Vert m(z))$, the KL to the learned marginal or prior (Eq. 5).
  - Minimising $D+\beta R$ (Eq. 6) gives the ELBO at β = 1.
  - Fig. 1 is a "phase diagram in the RD-plane".

### 18. `ma2020hsic`
Ma, W.-D. K., Lewis, J. P. & Kleijn, W. B. (2020). The HSIC Bottleneck: Deep Learning without Back-Propagation.
*AAAI* 34(04):5085–5092, doi:10.1609/aaai.v34i04.5950; arXiv:1908.01580.

- **Verified.**
  - The objective is $\arg\min\ \mathrm{nHSIC}(Z_i,X)-\beta\,\mathrm{nHSIC}(Z_i,Y)$ (Eq. 6), with a Gaussian kernel
    of width σ.
  - "In practice the results do depend somewhat on the chosen σ parameter", which supports our "still needs a kernel
    width".

### 19. `balestriero2025lejepa`
Balestriero, R. & LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.
arXiv:2511.08544 (v1 11 Nov 2025, v3 14 Nov 2025). No venue found.

- **Verified.**
  - SIGReg stands for Sketched Isotropic Gaussian Regularization (Sec. 4, Definition 2).
  - It averages, over $M$ random unit directions $a$, a univariate goodness-of-fit statistic of $a^\top f(x)$ against
    $\mathcal N(0,1)$.
  - It uses an average rather than the max, "to avoid sparse gradient".
  - The recommended statistic is Epps–Pulley, which is based on the characteristic function (Sec. 4.2.3,
    Algorithm 1).

### 20. `guo2005immse`
Guo, D., Shamai (Shitz), S. & Verdú, S. (2005). Mutual Information and Minimum Mean-Square Error in Gaussian
Channels. *IEEE Trans. Inf. Theory* 51(4):1261–1282, doi:10.1109/TIT.2005.844072; arXiv:cs/0412108.

- **$dI/d\mathrm{snr}=\tfrac12\mathrm{mmse}(\mathrm{snr})$ → Verified, with conditions.**
  - Theorem 1, Eq. 15: $\frac{d}{d\mathrm{snr}}I(X;\sqrt{\mathrm{snr}}X+N)=\frac12\mathrm{mmse}(X\mid\sqrt{\mathrm{snr}}X+N)$.
  - $I$ is in **nats**, $N\sim\mathcal N(0,1)$ is independent of $X$, and the input distribution needs
    $\mathbb EX^2<\infty$.
  - The vector form is Theorem 2 (Eq. 22).

### 21. `mcallester2020formal`
McAllester, D. & Stratos, K. (2020). Formal Limitations on the Measurement of Mutual Information. *AISTATS*, PMLR
108:875–884; arXiv:1811.04251.

- **Distribution-free high-confidence lower bounds are at most O(log N) → Verified.**
  - The abstract says this, and Theorem 1.1 makes it precise.
  - If a bound $B$ holds with probability ≥ 0.99 for every distribution, then on samples from any distribution, with
    $N\ge50$ and probability ≥ 0.96, $B\le2\ln N+5$.
  - This applies to *lower* bounds from samples only. It does not apply to our known-encoder upper bounds.

### 22. `goldfeld2021sliced`
Goldfeld, Z. & Greenewald, K. (2021). Sliced Mutual Information: A Scalable Measure of Statistical Dependence.
*NeurIPS* 34, pp. 17567–17578; arXiv:2110.05279.

- **Verified (bibliography).**
  - SMI is the average MI between random 1-D projections.
  - $SI\le I$, and SMI is zero iff the variables are independent.
  - Unlike MI, SMI can *increase* under deterministic processing.

### 23. LLM loss-weight controllers
- `li2024lossagent`: Li, B., Li, X., Lu, Y. & Chen, Z. (2024). LossAgent: Towards Any Optimization Objectives for
  Image Processing with LLM Agents. arXiv:2412.04090. arXiv only.
  **Verified.** An LLM "decide[s] the compositional weights for each loss" in a loss repository.
- `zhang2025interactive`: Zhang, W., Lu, Y. Y. & Deng, Y. (2025). Interactive Training: Feedback-Driven Neural
  Network Optimization. *EMNLP 2025 System Demonstrations*, pp. 851–861, doi:10.18653/v1/2025.emnlp-demos.65;
  arXiv:2510.02297.
  **Corrected.** It does not set loss weights. A human or AI agent adjusts optimiser hyperparameters (learning rate,
  gradient clipping), data and checkpoints during training. The LLM-agent case study tunes the learning rate.
- `ko2026dlc`: Ko, J. & Choi, J. (2026). DLC: A Metric-Guided Dynamic Loss Controller for Multi-Objective Training.
  arXiv:2610.11433 (8 Oct 2026; "Accepted to ACCV 2026").
  **Verified.** An "LLM-based controller" updates the loss-weight vector from quality metrics on a feedback subset.
  The task is image restoration.

### 24. `shalizi2001computational`
Shalizi, C. R. & Crutchfield, J. P. (2001). Computational Mechanics: Pattern and Prediction, Structure and
Simplicity. *J. Stat. Phys.* 104(3–4):817–879, doi:10.1023/A:1010388907793; arXiv:cond-mat/9907176. Numbering below
is from arXiv v2.

- **Causal states are the minimal sufficient statistic of the past for the future → Verified.**
  - Sec. V, "Optimalities and Uniqueness".
  - Theorem 1: causal states are maximally prescient. Corollary 1: they are sufficient statistics.
  - Theorem 2: they are minimal, $C_\mu(\hat R)\ge C_\mu(S)$ for every equally prescient rival.
  - Remark 3: "causal states are minimal sufficient statistics", since every prescient rival maps onto them by a
    function, almost everywhere.
  - Theorem 3: uniqueness.
  - Assumes discrete-valued, discrete-time, **stationary** processes (Sec. III). Our episodes are finite and
    non-stationary, so cite it as motivation, not as a theorem that applies directly.
