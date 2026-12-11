# Contrastive Generation II: Decoupling Diffusion Reinforcement Learning as Signed Pull and Push

::: note
This post is an expanded version of [FewStepRL](https://edapinenut.github.io/fewsteprl.page/) and of Examples 1 to 4 (AWM and DiffusionNFT in $x$-space, and the decoupling of their losses) and 8 and 9 (Few-step DiffusionOPSD, and ReFL as Few-step DiffusionOPSD) in its [paper](https://arxiv.org/abs/2611.08240). It compares the methods intuitively with toy experiments. For a more rigorous analysis, see the paper. If you find this post helpful, please 👍 it at the end of the page, or [cite the paper](#citation).
:::

![RL fine-tuning in one dimension (a 40-second video without sound). The data have two Gaussian peaks, and the upper one has the higher Reward. (1) The base model's ODE carries the noise (left) to the two peaks along transport curves, drawn against the noise level t. (2) Each rollout is scored against its group, blue if its Reward is above the mean and orange if below. (3) From a point x_t on a curve, the tangent ends at the clean prediction (circle), which each rollout pulls toward its endpoint or pushes away from it; this step is slowed down. (4) Averaged over the rollouts that pass through x_t, this gives the mean force on the curve at that point, global at high noise and local near the data. (5) Training, idealized as moving along the tilted targets p* ∝ p exp(Reward / τ) with τ decreasing, bends the curves toward the high peak and raises the generator's mass on it from 50% to 94%.](materials/intro.mp4)

The [first post](https://edapinenut.github.io/contrast_gen/) took few-step generators apart from a contrastive point of view, and found that three ways of training them use the same update. Each update moves a point produced by the generator toward a *positive* point, which carries information about the data, and away from a *negative* point, which describes the generator itself. This post takes the same contrastive view of one other family only, the reinforcement learning (RL) methods for ordinary diffusion and flow models. No few-step model is involved.

Five fine-tuning methods are compared: FlowGRPO, Advantage Weighted Matching (AWM), DiffusionNFT, DiffusionOPSD and ReFL. They are written in different spaces, namely transition likelihoods, velocity regression, implicit policies and reward gradients. We transform each loss into the $x$-space of the first post, where its gradient becomes the sum of two vectors. A *reward augmentation*, the contrastive update of the first post, moves the model's prediction along a displacement from a negative to a positive point, and the direction of that displacement comes either from the sign of a scalar, the advantage, or from the gradient of the reward. A *self-regression*, a constraint, pulls the prediction back toward an earlier model. In this form, the five methods differ in their anchors, weights and signed scalar, and FlowGRPO also in its moved point.

The video above illustrates, in one dimension, the signed pull and push of the group-advantage methods, with each step computed exactly and the training idealized as a path along the tilted targets. Training reshapes the transport curves of the base model. The forces act on the clean predictions that the points of the curves make, and they pull toward rollouts that did better than their group and push away from rollouts that did worse. At high noise these forces are averaged over rollouts from both peaks, and their combined effect moves the generator's mass toward the high reward.

Apart from this animation, all figures and numbers come from one 2D toy problem: the two-moons data of the first post, a flow-matching base model, and a reward that prefers one of the two moons, either smoothly or as a discrete success check without a gradient. An [interactive page](live/index.html) runs one outer iteration of each method in the browser, driven by its original loss, and replays the training runs.

---

## 1. Recap: positives and negatives in x-space


We keep the conventions of the first post. Data sit at noise level $t=0$ and noise at $t=1$, on the linear path $x_t=(1-t)\,x_0+t\,\epsilon$ with $\epsilon\sim\mathcal N(0,I)$. A velocity $v$ evaluated at a state $x_t$ defines a point at any level $r<t$ by one subtraction,

$$
X[x_t,v,r]=x_t-(t-r)\,v .
$$

Two facts make this map useful.

- **Velocities become x-space points.** For two velocities at the same state, $\|v_a-v_b\|^2=\|X[x_t,v_a,r]-X[x_t,v_b,r]\|^2/(t-r)^2$. Any squared velocity error is therefore a scaled squared distance between two points at level $r$, usually the clean level $r=0$.
- **Clean-level points are posterior means.** If $v$ is the marginal velocity of some distribution, $X[x_t,v,0]=\mathbb E[x_0\mid x_t]$ under that distribution (Appendix A). If $v$ is the conditional velocity $v_{\text{cond}}=\epsilon-x_0$ of one pair, $X[x_t,v_{\text{cond}},0]=x_0$ is the clean point of that pair.

In these terms, the first post wrote every distillation method as the *pull-push gradient*

$$
\nabla_\theta\mathcal L=-2W\Big(\frac{\partial x_{\text{pred}}}{\partial\theta}\Big)^{\!\top}\big(x_{\text{pos}}-x_{\text{neg}}\big),
\qquad
\mathcal L=W\,\big\|x_{\text{pred}}-\mathrm{sg}\big(x_{\text{pred}}+x_{\text{pos}}-x_{\text{neg}}\big)\big\|^2 ,
$$

where $\mathrm{sg}$ is the stop-gradient, $x_{\text{pred}}$ is the point the parameters move, and $W>0$ is a per-sample weight.

| | Moved point | Positive $x_{\text{pos}}$ | Negative $x_{\text{neg}}$ |
|---|---|---|---|
| Consistency | the student's jump $X[x_t,u_\theta,r]$ | an ODE solve of the teacher | the moved point itself, $\mathrm{sg}(x_{\text{pred}})$ |
| MeanFlow | the student's jump $X[x_t,u_\theta,r]$ | the teacher's tangent point $X[x_t,v_{\text{teacher}},r]$ | the student's tangent point $X[x_t,\mathrm{sg}(u_\theta)+J,r]$ |
| DMD | the student's sample $\hat x$ | the teacher's posterior mean at the renoised sample | the fake's posterior mean at the same state |

{#tbl:recap} In each row, the positive comes from a teacher fitted to the data, and the negative describes the model. The direction of the update is the difference of the two points, and every sample is always pulled toward its positive. RL has no teacher.

---

## 2. From distillation to RL: a signed scalar for optimization direction


### The objective has no teacher

RL fine-tuning raises the expected reward of the model's samples, $\mathbb E_{\hat x\sim p_\theta}[R(\hat x)]$, usually while keeping the model close to the pretrained one, the *reference*. With a penalty $\tau\,\mathrm{KL}(p_\theta\,\|\,p_{\text{ref}})$ the optimum has a closed form, the *tilted* distribution

$$
p^*_\tau(x)\;\propto\;p_{\text{ref}}(x)\,e^{R(x)/\tau}.
$$

No network gives the velocity of $p^*_\tau$, so there is no teacher to build a positive from. The methods studied here learn from two sources, the reward measured on the model's own samples and the gradient of the reward at a point.

### The rollout as the rewarded point

Take a sample $\hat x$ of the current model, a *rollout*, and noise it to a level $t$ with fresh noise, $\tilde x_t=(1-t)\,\hat x+t\,\epsilon$. Every method that renoises draws the level $t$ uniformly from $[0.02,0.98]$ in the experiments (Appendix E). The model's prediction from that state, and the same prediction by a frozen earlier version of the model (the *old policy*, which produced the rollout; in the experiments an exponential moving average of the model, Section 5.1), are

$$
\tilde x_\theta=X[\tilde x_t,v_\theta,0]=\tilde x_t-t\,v_\theta(\tilde x_t,t),
\qquad
\tilde x_{\text{old}}=X[\tilde x_t,v_{\text{old}},0].
$$

The conditional velocity of the pair $(\hat x,\epsilon)$ maps back to the rollout itself, $X[\tilde x_t,v_{\text{cond}},0]=\hat x$. Since the reward was measured on $\hat x$, the rollout is the *rewarded point*. A reward value on its own, however, does not tell us whether $\hat x$ is worth moving toward. A rollout with reward 0.4 is good if the others scored 0.2 and bad if they scored 0.8.

RL therefore attaches to each rollout a detached scalar $\omega$ that fixes the direction of the update, toward the rewarded point when $\omega>0$ and away from it when $\omega<0$. The usual choice is built on the *group-normalized advantage*. The old policy draws a group of rollouts, and each one is scored relative to its group,

$$
A^{(i)}=\frac{R^{(i)}-\operatorname{mean}(\{R\})}{\operatorname{std}(\{R\})+10^{-4}} .
$$

In a group with $A^{(1)}>A^{(2)}>0>A^{(3)}$, members 1 and 2 are both pulled toward their own samples, member 2 with a coefficient no larger than member 1's, and member 3 is pushed away from its sample. A sample with a high raw reward is still pushed away if its group did better.

### The decoupled gradient

We find that the five methods studied here can also be decoupled into the pull-push form of Section 1. Part of their gradient is

$$
\nabla_\theta\mathcal L_{\text{rwd}}=-2\,W_{\text{rwd}}\,\omega\,\Big(\frac{\partial\tilde x_\theta}{\partial\theta}\Big)^{\!\top}\big(\tilde x_{\text{rwd}}-\tilde x_{\text{base}}\big),
$$

where the *rewarded point* $\tilde x_{\text{rwd}}$ plays the positive $x_{\text{pos}}$, the *base anchor* $\tilde x_{\text{base}}$ plays the negative $x_{\text{neg}}$, $W_{\text{rwd}}\ge0$ is a weight, and the signed scalar $\omega$ sets whether the prediction approaches the rewarded point or moves away from it.

Besides this term, many RL fine-tuning methods keep the model close to an earlier policy. The constraint can be a KL loss toward the reference model, or a trust region that appears as soon as $v_\theta$ and $v_{\text{old}}$ disagree, as in DiffusionNFT's implicit policies (Section 3) or a moving base anchor (Section 4). Either way it adds a *self-regression* toward an anchor $\tilde x_{\text{reg}}$, usually the old or the reference model's prediction at the same state. Its gradient, and the mean-squared-error loss with that gradient, are

$$
\nabla_\theta\mathcal L_{\text{reg}}=2\,W_{\text{reg}}\Big(\frac{\partial\tilde x_\theta}{\partial\theta}\Big)^{\!\top}\big(\tilde x_\theta-\tilde x_{\text{reg}}\big),
\qquad
\mathcal L_{\text{reg}}=W_{\text{reg}}\,\|\tilde x_\theta-\tilde x_{\text{reg}}\|^2 .
$$

An RL loss can therefore be written as the sum of two terms,

$$
\mathcal L=\underbrace{W_{\text{rwd}}\,\|\tilde x_\theta-\mathrm{sg}(\tilde x_\theta+g)\|^2}_{\text{reward-augmentation}}+\underbrace{W_{\text{reg}}\,\|\tilde x_\theta-\tilde x_{\text{reg}}\|^2}_{\text{self-regression}},
\qquad g=\omega\,(\tilde x_{\text{rwd}}-\tilde x_{\text{base}}),
$$

with three detached anchors $\tilde x_{\text{rwd}},\tilde x_{\text{base}},\tilde x_{\text{reg}}$, two detached weights $W_{\text{rwd}},W_{\text{reg}}\ge0$ and the signed scalar $\omega$. The first square differentiates to $-2W_{\text{rwd}}\,g$ on $\tilde x_\theta$ (Appendix A), so the gradient is

$$
\boxed{\;\nabla_\theta\mathcal L
=-2\Big(\frac{\partial\tilde x_\theta}{\partial\theta}\Big)^{\!\top}\Big[\underbrace{W_{\text{rwd}}\,\omega\,\big(\tilde x_{\text{rwd}}-\tilde x_{\text{base}}\big)}_{\text{reward-augmentation}}\;-\;\underbrace{W_{\text{reg}}\big(\tilde x_\theta-\tilde x_{\text{reg}}\big)}_{\text{self-regression}}\Big]\;}
$$

If the network could move each prediction freely (Appendix C), a gradient step would move $\tilde x_\theta$ along the sum of two *forces*, $F_{\text{rwd}}=W_{\text{rwd}}\,\omega\,(\tilde x_{\text{rwd}}-\tilde x_{\text{base}})$ and $F_{\text{reg}}=-W_{\text{reg}}(\tilde x_\theta-\tilde x_{\text{reg}})$.

- **The first term is contrastive generation**, and we call it the *reward augmentation*. It has the positive, the negative and the direction of the first post, plus a sign. The scalar $\omega$ sets whether the prediction moves toward the rewarded point or away from it. Distillation is the case $\omega\equiv1$ and $W_{\text{reg}}=0$, with the teacher's prediction as the rewarded point.
- **The second term is a constraint**, and we call it the *self-regression*. It does not contain the reward. It pulls the prediction back toward an anchor and so limits how far the model can move. Toward the old policy's prediction $\tilde x_{\text{old}}$, it limits how far one batch of rollouts can move the model. The common velocity penalty $\lambda\|v_\theta-v_{\text{ref}}\|^2$, often called a KL term, is a self-regression toward the reference model's prediction, and by the identity of Section 1 it equals $(\lambda/t^2)\,\|\tilde x_\theta-\tilde x_{\text{ref}}\|^2$.

### Two sources of direction

The reward augmentation shows that the direction of an update can come from two places.

- **From the difference of two points.** Something outside the model provides a point that is expected to be better than the model's, at least for a small step: In distillation, it is the teacher's prediction, or in RL, it could be one step along the reward gradient in ReFL and DiffusionOPSD. Every sample can then be moved toward higher reward, with no sign to decide.
- **From the sign of a scalar.** The rewarded point is the model's own rollout, and the sign of the advantage sets whether it is approached or avoided. For one rollout, the displacement $\hat x-\tilde x_{\text{old}}$ points from the old policy's posterior mean to one particular sample, so its direction varies widely from one rollout to the next, and the useful signal lies in the average over rollouts. Averaged over the rollouts that could have produced the same noisy state, it is a covariance,

$$
\mathbb E\big[\omega\,(\hat x-\tilde x_{\text{old}})\mid\tilde x_t\big]=\operatorname{Cov}\big(\omega,\hat x\mid\tilde x_t\big),
$$

  because $\tilde x_{\text{old}}=\mathbb E[\hat x\mid\tilde x_t]$ under the old policy when $v_{\text{old}}$ is the marginal velocity of its rollouts (Appendix A), which a few-step sampler satisfies only approximately. The update moves the posterior mean toward the rollouts that scored above their group. At a high noise level the posterior spans the whole distribution and the comparison is global; at a low noise level it is local. Section 5.2 shows both regimes.

---

## 3. Five methods decoupled in x-space

**Notation.** Four of the five methods work on the same objects, introduced in Section 2:

- $\hat x$, a *rollout*: a sample drawn by the old policy, on which the reward is measured;
- $\tilde x_t=(1-t)\,\hat x+t\,\epsilon$, the rollout *renoised* to a level $t$ with fresh noise $\epsilon$; the tilde marks every point computed from this noisy state;
- $\tilde x_\theta=X[\tilde x_t,v_\theta,0]$ and $\tilde x_{\text{old}}=X[\tilde x_t,v_{\text{old}},0]$, the predictions of the clean sample made from $\tilde x_t$ by the model and by the old policy, that is, their posterior means given $\tilde x_t$ (Section 1);
- $v_{\text{cond}}=\epsilon-\hat x$, the conditional velocity of the pair $(\hat x,\epsilon)$, which maps back to the rollout, $X[\tilde x_t,v_{\text{cond}},0]=\hat x$;
- $A$, the group-normalized advantage of the rollout (Section 2).

FlowGRPO does not renoise. It trains on the transitions $(x_t,x_r)$ that its stochastic sampler took while drawing the rollout, and its moved point is the mean of such a transition, which we also write $\tilde x_\theta$ so that the five decompositions use one symbol for it.

For each method we give its loss $\mathcal L$ as its paper defines it, with any penalty toward the reference left out and treated separately as the velocity penalty. Transform the velocity to prediction in $x$-space, its gradient $\nabla_\theta\mathcal L$ rearranged into the boxed form of Section 2,

$$
\nabla_\theta\mathcal L=-2J^\top\big[W_{\text{rwd}}\,\omega\,(\tilde x_{\text{rwd}}-\tilde x_{\text{base}})-W_{\text{reg}}(\tilde x_\theta-\tilde x_{\text{reg}})\big],\qquad J=\frac{\partial\tilde x_\theta}{\partial\theta}.
$$

and then the anchors and weights read off from that form. Appendix B gives the remaining algebra, and Appendix D checks numerically that each decomposition reproduces the original gradient to machine precision.

### FlowGRPO: the transitions of a stochastic sampler

FlowGRPO ([Liu et al., 2025](https://arxiv.org/abs/2505.05470)) applies group-relative PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347); [Shao et al., 2024](https://arxiv.org/abs/2402.03300)) to a flow model. It replaces the ODE sampler by an SDE with the same marginals, whose Euler-Maruyama step from level $t$ to level $r$ is a Gaussian. To keep one notation for all methods, we write its mean as the moved point $\tilde x_\theta$ (this is the transition mean, usually written $\mu_\theta$):

$$
x_r=\tilde x_\theta+\sigma_k\,\xi,\qquad \tilde x_\theta=\alpha_t\,x_t-b_t\,v_\theta(x_t,t),\qquad \xi\sim\mathcal N(0,I),
$$

with coefficients $\alpha_t,b_t,\sigma_k$ fixed by the noise schedule (Appendix B), and $\tilde x_{\text{old}}=\alpha_t\,x_t-b_t\,v_{\text{old}}(x_t,t)$ the mean under the old policy. The step is a policy with a likelihood. FlowGRPO stores every transition $(x_t,x_r)$ of a rollout, scores it with the ratio $\rho=p_\theta(x_r\mid x_t)/p_{\text{old}}(x_r\mid x_t)$, and minimizes the clipped surrogate, where every transition of a rollout receives the advantage of its endpoint:

$$
\mathcal L_{\text{GRPO}}=-\min\big\{A\rho,\ A\,\mathrm{clip}(\rho,1-\varepsilon_{\text{clip}},1+\varepsilon_{\text{clip}})\big\},
\qquad
\log\rho=\frac{\|x_r-\tilde x_{\text{old}}\|^2-\|x_r-\tilde x_\theta\|^2}{2\sigma_k^2}.
$$

**The gradient.** On the unclipped side, $\nabla_\theta(-A\rho)=-A\rho\,\nabla_\theta\log\rho$ with $\nabla_\theta\log\rho=J^\top(x_r-\tilde x_\theta)/\sigma_k^2$. On the clipped side the loss is constant in $\theta$, and a detached indicator $\chi\in\{0,1\}$ is zero there. Hence

$$
\nabla_\theta\mathcal L_{\text{GRPO}}=-\frac{\chi A\rho}{\sigma_k^2}\,J^\top(x_r-\tilde x_\theta)
=-2J^\top\Big[\rho\cdot\frac{\chi A}{2\sigma_k^2}\,\big(x_r-\mathrm{sg}(\tilde x_\theta)\big)\Big].
$$

**The values.**

$$
\tilde x_{\text{rwd}}=x_r,\quad \tilde x_{\text{base}}=\mathrm{sg}(\tilde x_\theta),\quad W_{\text{rwd}}=\rho,\quad \omega=\frac{\chi A}{2\sigma_k^2},\quad W_{\text{reg}}=0.
$$

### AWM: advantage-weighted regression onto the rollout

AWM ([Xue et al., 2026](https://arxiv.org/abs/2509.25050)) observes that the flow-matching loss bounds the log-likelihood of a sample, so the policy gradient becomes the pretraining loss weighted by the advantage,

$$
\mathcal L_{\text{AWM}}=A\,w(t)\,\|v_\theta(\tilde x_t,t)-v_{\text{cond}}\|^2=A\,\frac{w(t)}{t^2}\,\|\tilde x_\theta-\hat x\|^2 ,
$$

where the second form uses $v_\theta-v_{\text{cond}}=(\hat x-\tilde x_\theta)/t$ (Section 1).

**The gradient.** The square differentiates to $2A(w/t^2)(\tilde x_\theta-\hat x)$ on the prediction, and $J^\top$ maps it to the parameters. Inside the bracket the prediction enters only through its current value, so it can be detached:

$$
\nabla_\theta\mathcal L_{\text{AWM}}=2A\,\frac{w}{t^2}\,J^\top(\tilde x_\theta-\hat x)
=-2J^\top\Big[\frac{w}{t^2}\cdot A\,\big(\hat x-\mathrm{sg}(\tilde x_\theta)\big)\Big].
$$

**The values.**

$$
\tilde x_{\text{rwd}}=\hat x,\quad \tilde x_{\text{base}}=\mathrm{sg}(\tilde x_\theta),\quad W_{\text{rwd}}=\frac{w(t)}{t^2},\quad \omega=A,\quad W_{\text{reg}}=0 .
$$

 For $A>0$ it is a plain regression onto the rollout. For $A<0$ it is a regression *away* from the rollout, which pushes the prediction harder the farther it gets and has no finite minimum. 

<details>
<summary>Why does a negative advantage have no finite minimum?</summary>

As a function of the prediction, the loss of one rollout is a quadratic, and its gradient grows with the distance to the rollout:

$$
\mathcal L_{\text{AWM}}(\tilde x_\theta)=A\,\frac{w}{t^2}\,\|\tilde x_\theta-\hat x\|^2 ,
\qquad
\Big\|\frac{\partial\mathcal L_{\text{AWM}}}{\partial\tilde x_\theta}\Big\|=2|A|\,\frac{w}{t^2}\,\|\tilde x_\theta-\hat x\| .
$$

For $A>0$ the quadratic is convex, with its minimum at $\hat x$, and gradient descent converges there. For $A<0$ it is concave. Its only stationary point, $\hat x$, is a maximum, and the loss decreases without bound away from it. Any descent method therefore moves the prediction away from $\hat x$, whatever the optimizer, and the farther the prediction gets, the larger the gradient. With the velocity penalty toward the old policy, a self-regression with weight $\lambda/t^2$, the loss becomes

$$
\frac1{t^2}\Big[wA\,\|\tilde x_\theta-\hat x\|^2+\lambda\,\|\tilde x_\theta-\tilde x_{\text{old}}\|^2\Big],
$$

a quadratic whose coefficient of $\|\tilde x_\theta\|^2$ is $(wA+\lambda)/t^2$. When $wA>-\lambda$ it is convex again, with its minimum at $(\lambda\tilde x_{\text{old}}+wA\,\hat x)/(\lambda+wA)$. When $wA<-\lambda$ it stays concave, and the prediction is still pushed away (Appendix C).

</details>

### DiffusionNFT: two implicit policies

DiffusionNFT ([Zheng et al., 2026](https://arxiv.org/abs/2509.16117)) maps the advantage to a bounded optimality probability $\hat r=\tfrac12+\tfrac12\,\mathrm{clip}(A,-1,1)$ and builds two *implicit policies* from the trainable velocity and the frozen old one, $v^\pm=(1\mp\beta)\,v_{\text{old}}\pm\beta\,v_\theta$. Both are regressed onto the conditional velocity, the positive one with weight $\hat r$ and the negative one with weight $1-\hat r$:

$$
\mathcal L_{\text{NFT}}=\hat r\,\|v^+-v_{\text{cond}}\|^2+(1-\hat r)\,\|v^--v_{\text{cond}}\|^2 .
$$

In $x$-space the two branches are $\tilde x^\pm=X[\tilde x_t,v^\pm,0]=\tilde x_{\text{old}}\pm\beta(\tilde x_\theta-\tilde x_{\text{old}})$, reflections of each other about the old prediction, and the loss is

$$
\mathcal L_{\text{NFT}}=\frac1{t^2}\Big[\hat r\,\|\tilde x^+-\hat x\|^2+(1-\hat r)\,\|\tilde x^--\hat x\|^2\Big].
$$

**The gradient.** Write $d_{\text{old}}=\tilde x_\theta-\tilde x_{\text{old}}$, so that $\tilde x^\pm-\hat x=(\tilde x_{\text{old}}-\hat x)\pm\beta d_{\text{old}}$ and $\partial\tilde x^\pm/\partial\tilde x_\theta=\pm\beta$. The negative branch enters with a minus sign. Its terms in $\beta d_{\text{old}}$ add to those of the positive branch, and the terms in $\tilde x_{\text{old}}-\hat x$ combine into $2\hat r-1=\mathrm{clip}(A,-1,1)$:

$$
\nabla_\theta\mathcal L_{\text{NFT}}
=\frac{2\beta}{t^2}J^\top\Big[\hat r\,(\tilde x^+-\hat x)-(1-\hat r)\,(\tilde x^--\hat x)\Big]
=-2J^\top\Big[\frac{\beta^2}{t^2}\cdot\frac{\mathrm{clip}(A,-1,1)}{\beta}\,(\hat x-\tilde x_{\text{old}})-\frac{\beta^2}{t^2}\,(\tilde x_\theta-\tilde x_{\text{old}})\Big].
$$

**The values.**

$$
\tilde x_{\text{rwd}}=\hat x,\quad \tilde x_{\text{base}}=\tilde x_{\text{reg}}=\tilde x_{\text{old}},\quad W_{\text{rwd}}=W_{\text{reg}}=\frac{\beta^2}{t^2},\quad \omega=\frac{\mathrm{clip}(A,-1,1)}{\beta}.
$$

DiffusionNFT has both terms, with equal weights. Its reward displacement is fixed during an iteration, because both its ends are detached, and the self-regression balances it at the fixed point $\tilde x_\theta=\tilde x_{\text{old}}+\omega\,(\hat x-\tilde x_{\text{old}})$. Averaged over the rollouts that could have produced one noisy state, that fixed point is the old posterior mean shifted by $\operatorname{Cov}(\mathrm{clip}(A,-1,1),\hat x\mid\tilde x_t)/\beta$.

### DiffusionOPSD: points built by the reward gradient

DiffusionOPSD ([Zhou et al., 2026](https://arxiv.org/abs/2608.24646)) keeps DiffusionNFT's two branches but regresses them onto *constructed* points instead of the rollout. Starting from $\tilde x_{\text{old}}$, it takes $M$ normalized reward-gradient steps up and $M$ down inside a trust radius $\kappa$,

$$
\tilde x^{[m+1]}_\pm=\tilde x^{[m]}_\pm\pm h\,\frac{\nabla R(\tilde x^{[m]}_\pm)}{\|\nabla R(\tilde x^{[m]}_\pm)\|},\qquad h=\frac{\eta\kappa}{M},
$$

with $\eta\in(0,1]$ the fraction of the trust radius the $M$ steps cover. We call $\eta\kappa$ the *step budget*. With these normalized steps it is the length of the chain of steps, and approximately the distance from $\tilde x_{\text{old}}$ at which a constructed point lands when the direction of $\nabla R$ varies little along it.

The two chains of steps end at the constructed points $\tilde x_\pm$, and DiffusionOPSD regresses DiffusionNFT's two branches $\tilde x^\pm$ onto them,

$$
\mathcal L_{\text{OPSD}}=a_+\,\|\tilde x^+-\tilde x_+\|^2+a_-\,\|\tilde x^--\tilde x_-\|^2,\qquad a_+=\frac{\hat r}{\gamma_+},\quad a_-=\frac{1-\hat r}{\gamma_-},
$$

with detached normalizers $\gamma_\pm$, the mean absolute residual of each branch.

**The gradient.** With $d_{\text{old}}=\tilde x_\theta-\tilde x_{\text{old}}$ and the displacements $\Delta_\pm=\tilde x_\pm-\tilde x_{\text{old}}$, the residuals are $\tilde x^+-\tilde x_+=\beta d_{\text{old}}-\Delta_+$ and $\tilde x^--\tilde x_-=-\beta d_{\text{old}}-\Delta_-$. Since $\partial\tilde x^\pm/\partial\tilde x_\theta=\pm\beta$, and with $W=\beta^2(a_++a_-)$,

$$
\nabla_\theta\mathcal L_{\text{OPSD}}
=2\beta J^\top\big[a_+(\beta d_{\text{old}}-\Delta_+)+a_-(\beta d_{\text{old}}+\Delta_-)\big]
=-2J^\top\Big[W\omega_1\,(\tilde x_+-\tilde x_{\text{old}})+W\omega_2\,(\tilde x_--\tilde x_{\text{old}})-W\,(\tilde x_\theta-\tilde x_{\text{old}})\Big],
$$

the boxed form with two reward terms, one per constructed point, where $W\omega_1=\beta a_+$ and $W\omega_2=-\beta a_-$.

**The values.**

$$
\tilde x_{\text{rwd},1}=\tilde x_+,\ \ \omega_1=\frac{a_+}{\beta(a_++a_-)}\ge0,\qquad
\tilde x_{\text{rwd},2}=\tilde x_-,\ \ \omega_2=-\frac{a_-}{\beta(a_++a_-)}\le0,
$$

$$
\tilde x_{\text{base}}=\tilde x_{\text{reg}}=\tilde x_{\text{old}},\qquad W_{\text{rwd}}=W_{\text{reg}}=\beta^2(a_++a_-).
$$

The ascent point enters with $\omega_1\ge0$ and the descent point with $\omega_2\le0$, so both branches move the prediction approximately along $+\nabla R$ (exactly so when the direction of $\nabla R$ varies little over the trust radius, Appendix B). The advantage changes neither the direction nor the total coefficient, $|\omega_1|+|\omega_2|=1/\beta$; it only redistributes it between the two branches.

The length of the reward gradient is removed twice. The steps are normalized, so the displacements are $\Delta_\pm\approx\pm\eta\kappa\,\nabla R/\|\nabla R\|$, whatever the slope. The normalizers then divide out the length that remains. At $\theta=\theta_{\text{old}}$ the residual of each branch is the step itself, so $\gamma_\pm\approx c\,\eta\kappa$, with a factor $c$ between $1/2$ and $1/\sqrt2$ that depends only on the direction of $\nabla R$. The reward force is therefore

$$
F_{\text{rwd}}=\beta\,(a_+\Delta_+-a_-\Delta_-)\approx\frac{\beta}{c}\,\frac{\nabla R}{\|\nabla R\|},
$$

with a length between $\sqrt2\,\beta$ and $2\beta$ for every rollout, whatever its reward, the slope of the reward under it, the step budget $\eta\kappa$ or the number of steps $M$. At the fixed point the prediction sits about $\eta\kappa/\beta$ from $\tilde x_{\text{old}}$ along $\nabla R$. Section 5.4 (Part III) measures the effect. In the experiments, DiffusionOPSD therefore takes raw steps $\tilde x\leftarrow\tilde x\pm h\nabla R$, which apply the step budget to $\nabla R$ itself and land at $\eta\kappa\|\nabla R\|$ from $\tilde x_{\text{old}}$, together with a fixed normalizer $\gamma_\pm=\eta\kappa$; both keep the length (Appendix B), and with them DiffusionOPSD ends level with ReFL (Section 5.3).

### ReFL: the reward gradient itself

ReFL ([Xu et al., 2023](https://arxiv.org/abs/2304.05977)) and its relatives ([Clark et al., 2024](https://arxiv.org/abs/2309.17400)) maximize the reward of a one-step prediction from a noisy state, which this post draws by renoising the rollout to a level $t$ from the same range $[0.02,0.98]$ as the other methods (Appendix E),

$$
\mathcal L_{\text{ReFL}}=-R(\tilde x_\theta).
$$

**The gradient.** The chain rule gives $-J^\top\nabla R(\tilde x_\theta)$. Writing the gradient of the reward as the difference between a point one gradient step ahead and the prediction itself, both detached,

$$
\nabla_\theta\mathcal L_{\text{ReFL}}=-J^\top\nabla R(\tilde x_\theta)
=-2J^\top\Big[1\cdot\frac{1}{2}\,\Big(\big(\mathrm{sg}(\tilde x_\theta)+\nabla R(\mathrm{sg}(\tilde x_\theta))\big)-\mathrm{sg}(\tilde x_\theta)\Big)\Big].
$$

**The values.**

$$
\tilde x_{\text{rwd}}=\mathrm{sg}(\tilde x_\theta)+\nabla R\big(\mathrm{sg}(\tilde x_\theta)\big),\quad \tilde x_{\text{base}}=\mathrm{sg}(\tilde x_\theta),\quad W_{\text{rwd}}=1,\quad \omega=\frac{1}{2},\quad W_{\text{reg}}=0 .
$$

The decomposition is exact, and the rewarded point is one reward-gradient step from the prediction itself. If we set DiffusionOPSD with one ascent step, no descent branch and no self-regression , it then can be a detached *proxy* of ReFL, and at $\theta=\theta_{\text{old}}$ the two move every prediction in the same direction. The difference is the length, which ReFL takes from $\|\nabla R\|$ and the proxy normalizes away, twice. With raw steps and a fixed normalizer, the proxy is ReFL exactly at $\theta=\theta_{\text{old}}$, up to a constant factor (Appendix D). Section 5.4 (Part III) shows that dividing the length out changes where the mass goes.

### Side by side

| | Moved point $\tilde x_\theta$ | $\tilde x_{\text{reg}}$ | $\tilde x_{\text{base}}$ | $\tilde x_{\text{rwd}}$ | $W_{\text{reg}}$ | $W_{\text{rwd}}$ | $\omega$ | Direction from |
|---|---|---|---|---|---|---|---|---|
| FlowGRPO | transition mean $\tilde x_\theta$ at level $r$ (the $\mu_\theta$ of FlowGRPO) | none | $\mathrm{sg}(\tilde x_\theta)$ | action $x_r$ | 0 | $\rho$ | $\chi A/2\sigma_k^2$ | sign of $A$ |
| AWM | $X[\tilde x_t,v_\theta,0]$ | none | $\mathrm{sg}(\tilde x_\theta)$ | rollout $\hat x$ | 0 | $w/t^2$ | $A$ | sign of $A$ |
| DiffusionNFT | $X[\tilde x_t,v_\theta,0]$ | $\tilde x_{\text{old}}$ | $\tilde x_{\text{old}}$ | rollout $\hat x$ | $\beta^2/t^2$ | $\beta^2/t^2$ | $\mathrm{clip}(A,-1,1)/\beta$ | sign of $A$ |
| DiffusionOPSD | $X[\tilde x_t,v_\theta,0]$ | $\tilde x_{\text{old}}$ | $\tilde x_{\text{old}}$ | $\tilde x_+$ and $\tilde x_-$ | $\beta^2(a_++a_-)$ | $\beta^2(a_++a_-)$ | $\omega_1\ge0,\ \omega_2\le0$ | direction of $\nabla R$ |
| ReFL | $X[\tilde x_t,v_\theta,0]$ | none | $\mathrm{sg}(\tilde x_\theta)$ | $\mathrm{sg}(\tilde x_\theta)+\nabla R$ | 0 | 1 | $1/2$ | $\nabla R$ with its length |
| velocity penalty | $X[\tilde x_t,v_\theta,0]$ | $\tilde x_{\text{ref}}$ | none | none | $\lambda/t^2$ | 0 | none | none |

{#tbl:side-by-side} The five methods and the velocity penalty in the decoupled form of Section 2.

### Code

The whole family is one loss with different arguments. In the illustrative code below, `sg` is the stop-gradient, `x_t` is the renoised rollout and `A` the advantage; `(x_t, x_r)` is a stored SDE transition for FlowGRPO.

```python
def X(x_t, v, t, r=0.0):
    return x_t - (t - r) * v

def decoupled_loss(x_z, x_reg, x_base, x_rwd, W_reg, W_rwd, omega):
    """W_reg |x_z - x_reg|^2 + W_rwd |x_z - sg(x_z + g)|^2 with g = omega (x_rwd - x_base)."""
    g = sg(omega * (x_rwd - x_base))
    l_reg = 0 if x_reg is None else W_reg * ((x_z - x_reg) ** 2).sum(-1)
    return (l_reg + W_rwd * ((x_z - sg(x_z + g)) ** 2).sum(-1)).mean()

x_z, x_old = X(x_t, v_theta(x_t, t), t), X(x_t, sg(v_old(x_t, t)), t)

# AWM: a moving base anchor and the signed advantage.
awm = decoupled_loss(x_z, None, sg(x_z), x_hat, 0, 1 / t**2, A)
# DiffusionNFT: self-regression to the old prediction and a fixed displacement.
nft = decoupled_loss(x_z, x_old, x_old, x_hat, beta**2 / t**2, beta**2 / t**2, clip(A, -1, 1) / beta)
# ReFL: the rewarded point is one gradient step from the prediction itself.
refl = decoupled_loss(x_z, None, sg(x_z), sg(x_z) + grad_R(sg(x_z)), 0, 1, 1 / 2)
# FlowGRPO: the moved point is the mean of a stored transition x_t -> x_r (its mu), pulled toward the action x_r.
x_z_sde = alpha * x_t - b * v_theta(x_t, t)
grpo = decoupled_loss(x_z_sde, None, sg(x_z_sde), x_r, 0, rho, chi * A / (2 * s**2))
```

DiffusionOPSD adds a second reward square for its descent point. The demo implements all five as one trainer whose subclasses mainly override the `anchors` and `weights` hooks, together with an `original_loss` for the gradient check (see Code).

---

## 4. The design space


In the same form, the methods differ mainly in four choices besides the per-sample weight, and Sections 5.4 and 5.5 vary them one at a time.

**Where the rewarded point comes from.** It can be the rollout (AWM, DiffusionNFT), which has a measured reward but no direction of its own, so it needs a signed $\omega$. It can be the action of a stored transition (FlowGRPO), which makes the direction the sampling noise. Or it can be constructed from the reward gradient (DiffusionOPSD, ReFL). A constructed point lies at a higher reward than the prediction to first order in the step size (DiffusionOPSD adds a descent point with $\omega_2\le0$, which moves the prediction the same way), so every sample is moved toward higher reward, but it requires a differentiable reward, and in this toy the construction worked best when it kept the length of the gradient as well as its direction (Section 5.4, Part III).

**The base anchor $\tilde x_{\text{base}}$, moving or fixed.** AWM, FlowGRPO and ReFL measure the reward displacement from the moving point $\mathrm{sg}(\tilde x_\theta)$; DiffusionNFT and DiffusionOPSD from the fixed point $\tilde x_{\text{old}}$. The two are related by an exact identity,

$$
W_{\text{rwd}}\,\omega\,\big(\tilde x_{\text{rwd}}-\mathrm{sg}(\tilde x_\theta)\big)
=W_{\text{rwd}}\,\omega\,\big(\tilde x_{\text{rwd}}-\tilde x_{\text{old}}\big)-W_{\text{rwd}}\,\omega\,\big(\tilde x_\theta-\tilde x_{\text{old}}\big),
$$

so a moving base anchor is a fixed one plus a self-regression toward $\tilde x_{\text{old}}$ whose weight is $W_{\text{rwd}}\,\omega$. With $\beta=1$ and $w(t)=1$, AWM is DiffusionNFT with the clip removed and the self-regression weight $1/t^2$ replaced by $A/t^2$. For rollouts with $A>0$ the hidden self-regression attracts, as in DiffusionNFT. For rollouts with $A<0$ it *repels* the prediction from the old one, and nothing in the loss bounds it. FlowGRPO has the same hidden term, bounded by its ratio clip. At $\theta=\theta_{\text{old}}$ the two base anchors coincide, and they differ as far as the model differs from the old policy, which in the experiments includes the lag of the exponential moving average (Section 5.1) as well as the steps within an iteration.

**The signed scalar.** $\omega$ is the raw advantage in AWM and FlowGRPO, the clipped advantage in DiffusionNFT, and a fixed sign in DiffusionOPSD and ReFL. Its magnitude on the best rollouts sets the length of their pull, and its negative values determine whether the worst rollouts are pushed away or merely ignored.

**The self-regression.** It is built in toward $\tilde x_{\text{old}}$ (DiffusionNFT, DiffusionOPSD), hidden in a moving base anchor with the sign of $\omega$ (AWM, FlowGRPO), or added as a velocity penalty toward the reference. A self-regression toward $\tilde x_{\text{old}}$ limits each iteration, because the old policy is refreshed from the model. A self-regression toward $\tilde x_{\text{ref}}$ limits the total drift, because the reference never moves.

---

## 5. Toy experiments


### 5.1 Setup and the base model

**Data, base model and samplers.** The data are the two moons of the first post (noise 0.05, standardized with one isotropic scale). The base model is a 4×256 MLP trained by flow matching for 20k steps. Sampled with a 100-step RK4 solve of its ODE it matches held-out data to the precision of the estimator, so the errors below come from the samplers. The default samplers are 8 and 16 uniform Euler steps of the ODE. FlowGRPO rolls out with the Euler-Maruyama SDE on the same grid, with noise level $\varsigma_0=0.7$.

**Rewards.** The *two-moons reward*, used everywhere unless stated, is smooth. Two Gaussian bumps of width $\sigma_R=0.5$ in standardized coordinates sit at the midpoints of the two arcs, on the data. The bump on the upper moon has height 1 and the bump on the lower moon height 0.5, so the lower peak is a local maximum and the upper one the global maximum. Two variants appear later. The *discrete reward* is $R=\mathbf 1[\|x-x_c\|<r_{\text{disk}}]$, one inside a disk around the high peak and zero outside, with no gradient to follow. Section 5.6 studies it with two radii, 0.5 and 0.25. The *off-manifold reward*, also in Section 5.6, moves the high peak away from the data.

**Metrics.** We report the mean reward; the *mass on the high moon*, the fraction of samples whose nearest held-out data point lies on the upper moon; $\mathrm{KL}(\text{model}\,\|\,\text{base})$ and $\mathrm{KL}(\text{base}\,\|\,\text{model})$, estimated with 5 nearest neighbours against the base model's own $K$-step samples drawn from other noises, and we call the first of the two the *drift* from the base model; $\mathrm{KL}(\text{model}\,\|\,p^*_{0.2})$; and the *off-manifold fraction*, the share of samples farther from the held-out data than 99% of data points are from each other.

**The tilted targets.** Samples of $p^*_\tau\propto p\,e^{R/\tau}$, with $p$ the base model, come from importance resampling. We draw $N=100{,}000$ samples $\{x_i\}_{i=1}^{N}$, $x_i\sim p$, with the $K$-step ODE of the base model, give each the weight

$$
u_i=\frac{e^{R(x_i)/\tau}}{\sum_{j=1}^{N}e^{R(x_j)/\tau}},
$$

and draw $n=4{,}000$ of them without replacement, each $x_i$ with probability proportional to $u_i$. The weighted pool $\sum_i u_i\,\delta_{x_i}$ estimates $p^*_\tau$ consistently, because $\mathbb E_{p^*_\tau}[f]=\mathbb E_p[f\,e^{R/\tau}]/\mathbb E_p[e^{R/\tau}]$ for any $f$. The draws are close to independent samples of it as long as the weight is spread over many more points than are drawn. The effective sample size $(\sum_i u_i)^2/\sum_i u_i^2$ is at least 6,300 for $\tau=0.1$, and about 15,000 (two-moons reward) and 29,000 (off-manifold reward) for $\tau=0.2$, all above $n$; no single sample carries more than 0.09% of the weight. The resampled points are base samples themselves, so $p^*_\tau$ never leaves the support of the base model. The base table below uses $\tau\in\{0.1,0.2,0.5\}$, and the metric $\mathrm{KL}(\text{model}\,\|\,p^*_{0.2})$ uses $\tau=0.2$.

| samples | KL<br>(samples ‖ data) | KL<br>(data ‖ samples) | SW2 | mass on the high moon | off-manifold | reward |
|---|---|---|---|---|---|---|
| held-out data | -0.002 | -0.004 | 0.042 | 0.503 | 0.010 | 0.230 |
| base, RK4 with 100 steps | -0.008 | -0.004 | 0.039 | 0.501 | 0.014 | 0.228 |
| base, ODE with 8 Euler steps | 0.375 | 0.176 | 0.115 | 0.500 | 0.052 | 0.229 |
| base, ODE with 16 Euler steps | 0.114 | 0.033 | 0.062 | 0.503 | 0.024 | 0.230 |
| base, SDE with 8 steps | 0.020 | 0.133 | 0.065 | 0.490 | 0.089 | 0.230 |
| base, SDE with 16 steps | -0.006 | -0.005 | 0.067 | 0.515 | 0.023 | 0.235 |
| tilted target $p^*_{0.5}$ | 0.332 | 0.184 | 0.344 | 0.600 | 0.022 | 0.426 |
| tilted target $p^*_{0.2}$ | 1.375 | 1.271 | 0.911 | 0.840 | 0.016 | 0.756 |
| tilted target $p^*_{0.1}$ | 2.444 | 4.482 | 1.233 | 0.985 | 0.007 | 0.924 |

{#tbl:base} The 16-step ODE is close to the data (KL 0.11), and the 8-step ODE is visibly blurred (KL 0.38), with the error of the first post's teacher (0.08 and 0.30). Its SDE counterpart is closer to the data in KL at both depths, but the 8-step SDE puts more mass off the moons. The base model collects a mean reward of 0.23 and splits its mass evenly between the moons. The tilted target at $\tau=0.2$ keeps 84% of its mass on the high moon, close to the peak, and stays on the data.

![(a) The reward and the data. (b) 16-step samples of the base model. (c) The tilted target p* ~ p_base exp(R / 0.2). (d) The off-manifold reward of Section 5.6 and its tilted target, which stays on the data.](materials/reward_landscape.png)

**RL setup.** Every run starts from the base model and takes 300 outer iterations. Each iteration draws 512 rollouts from the old policy (32 groups of 16, advantages normalized by the group mean and the batch standard deviation) and takes 4 Adam steps (learning rate $3\times10^{-5}$), each with fresh randomness per rollout: a new noise level $t$ and noise $\epsilon$ for AWM, DiffusionNFT, DiffusionOPSD and ReFL, a new stored transition for FlowGRPO. The old policy is then refreshed as an exponential moving average of the model, with the decay schedule of DiffusionNFT. No velocity penalty is used unless stated. The method-specific settings are in Appendix E. Each run takes about 80 seconds on one CPU thread, and every number is a mean over three seeds.

### 5.2 The forces

::: tldr
**Q:** Do the forces of the decomposition act as derived?

**A:** Yes, in this toy. At high noise the group-advantage methods move whole regions of the distribution toward the better moon, and the reward-gradient methods push each prediction along the reward gradient at that prediction, which between the moons points toward the taller bump, and left to run on one batch, DiffusionNFT, DiffusionOPSD and the penalized AWM move each prediction close to the fixed point their decomposition predicts, FlowGRPO stops where its ratio clip closes, and ReFL climbs to a peak of the reward.
:::

The figure below shows the mean update of the moved point at the start of training, binned by the position of the point, at two noise levels.

![Mean update F_reg + F_rwd of the moved point at the start of training, binned by its position, for the five methods at noise level t = 0.8 (top) and t = 0.3 (bottom). FlowGRPO acts on the stored transitions at the nearest grid level and is averaged over eight times more rollouts here so that its mean rises above the sampling noise.](materials/update_field.png)

At $t=0.8$ the predictions are posterior means given a very noisy state, and they lie in a band between the moons. The covariance of Section 2 then runs over rollouts from both moons, and AWM and DiffusionNFT push the whole band toward the high moon. FlowGRPO does the same over the whole plane, because its moved points are noisy states of the sampler rather than posterior means. DiffusionOPSD and ReFL push mostly up, along the reward gradient with its length, longest on the slopes of the taller bump and short near the low peak. At $t=0.3$ the four renoising methods are local and point toward the nearer peak on both moons, and FlowGRPO's field is still noisy around the high peak, because its per-transition force points along the sampling noise, so its mean appears only after many rollouts, here eight times more than for the other methods.

The next figure follows one outer iteration step by step. From the base model, with 64 rollouts and one noise draw each at the fixed noise level $t=0.3$, every method takes 300 optimizer steps on its own loss. With so few rollouts the network can move each prediction almost independently, so each prediction follows its force to the fixed point of its decomposition. The three columns are the rollout nearest the high peak, the rollout nearest the low peak, which still scores above its group, and the rollout with the lowest reward.

![One outer iteration, step by step. Rows: the five methods. Columns: three rollouts. Arrows: the forces at the first inner step. Black line: the path of the prediction over 300 inner steps. The purple cross marks the fixed point that the decomposition predicts.](materials/forces.png)

![The same iteration as an animation, with the forces at the current inner step.](materials/forces.gif)

- **DiffusionNFT** moves each prediction to $\tilde x_{\text{old}}+\omega(\hat x-\tilde x_{\text{old}})$ (final distances to that point 0.22, 0.03 and 0.002; the first rollout shares the network with its neighbours). The repelled rollout ends on the far side of $\tilde x_{\text{old}}$, at a finite distance.
- **AWM** without any penalty diverges: the predictions of the repelled rollouts have no finite minimum (Section 3) and carry the whole network with them (the predictions moved by more than 1000). The figure shows AWM with its velocity penalty toward the old policy ($\lambda=2$), which reaches its fixed points to within 0.03.
- **FlowGRPO** moves each transition mean by 0.05 to 0.15 and then stops, because the ratio leaves the clip range and $\chi$ switches the gradient off.
- **DiffusionOPSD** moves each prediction to its fixed point $\tilde x_{\text{old}}+\omega_1\Delta_++\omega_2\Delta_-$, about $(\eta\kappa/\beta)\,\nabla R$ from the old prediction with the settings of Appendix E, whatever the rollout's advantage (moved by 0.58, 0.40 and 0.007; final distances to the fixed point 0.007, 0.019 and 0.003). The rollout with the lowest reward lies where the reward is flat, so its prediction barely moves.
- **ReFL** has no fixed point except a peak of the reward. Its predictions move by 0.98, 0.22 and 1.86, each to the peak its ascent leads to.

The [interactive page](live/index.html) runs this experiment live, with the base network evaluated in the browser. There, each prediction moves by gradient descent on the method's *original* loss (the PPO surrogate, the weighted regression, the two implicit policies, the two constructed points, or the negative reward), and the anchors and the two forces of the decoupled gradient are drawn on top. The page checks at every step that the force $-\tfrac12\nabla\mathcal L$ of the original loss and the decoupled force $F_{\text{reg}}+F_{\text{rwd}}$ agree, to about $10^{-10}$ with central differences. The noise level, the velocity penalty, the method parameters and the rollouts can all be changed, and a selected rollout can be dragged to change its reward.

### 5.3 Training behaviour of the five methods

::: tldr
**Q:** What do the five methods do when each is trained with its own settings and no penalty?

**A:** All five raise the reward from 0.23 to above 0.97 while drifting 4.2 to 39 nats from the base model, measured by $\mathrm{KL}(\text{model}\,\|\,\text{base})$, and AWM's and DiffusionNFT's samples leave the data during training.
:::

Each method runs with its own settings (Appendix E), without a velocity penalty, for 300 iterations of 512 rollouts. This section compares how the five methods train and where they end, metric by metric. Section 5.4 analyzes the differences one ingredient at a time, and Section 5.5 measures the reward each method collects per nat of drift.

![Mean reward, mass on the high moon, KL(model || base) and off-manifold fraction over training, 16-step samples, mean and range over three seeds.](materials/rl_curves_k16.png)

![16-step samples of the five methods over training (seed 0), on top of the reward (yellow-to-green gradient with contour lines every 0.1), with the reward curves.](materials/rl_samples_k16.gif)

| method | reward | mass on the high moon | KL<br>(model ‖ base) | KL<br>(base ‖ model) | KL<br>(model ‖ $p^*_{0.2}$) | off-manifold |
|---|---|---|---|---|---|---|
| FlowGRPO | 0.998 | 1.000 | 39.0 | 7.69 | 36.9 | 0.000 |
| AWM | 0.992 | 1.000 | 29.3 | 7.32 | 26.7 | 0.001 |
| DiffusionNFT | 0.976 | 0.999 | 10.0 | 6.72 | 8.05 | 0.004 |
| DiffusionOPSD | 0.980 | 0.991 | 4.20 | 4.81 | 1.60 | 0.001 |
| ReFL | 0.981 | 0.992 | 4.21 | 4.97 | 1.62 | 0.002 |

{#tbl:main} Final metrics after 300 iterations with 16-step samples (4000 samples, mean over three seeds; standard deviations are below 0.01 for the reward and the mass, and in Appendix E).

**Without a penalty, all five collapse toward the high peak.** All five methods raise the reward from 0.23 and move the mass to the high moon. The three group-advantage methods end with at least 99.9% of their mass on the high moon, a reward above 0.97 and a KL to the base model between 10 and 39 nats. DiffusionOPSD and ReFL both end at 4.2 nats, with 99% of the mass on the high moon. None of them approaches $p^*_{0.2}$ (@tbl:main), and in this toy a velocity penalty brings the runs much closer to the frontier traced by the tilted targets (Section 5.5).

**Speed.** AWM and DiffusionNFT move the mass first, reaching 90% on the high moon after 90 iterations, against 110 for DiffusionOPSD and ReFL and 190 for FlowGRPO (@fig:rl_curves_k16). The reward rises in a different order. DiffusionOPSD and ReFL have the highest rewards at iteration 100 (0.75 and 0.76), because their samples first move to the peak of their own moon (@fig:rl_samples_k16), while FlowGRPO, with the lowest reward at iteration 100 (0.42), ends with the highest (0.998).

**Excursions off the data.** During training, AWM's and DiffusionNFT's samples temporarily leave the data manifold, a phase we call an *excursion*. Their off-manifold fraction rises to 0.93 (iteration 120) and 0.95 (iteration 160) and later falls back, although the reward peak lies on the data. The samples pass beyond the upper arc and only later concentrate near the peak (@fig:rl_curves_k16, @fig:rl_samples_k16). FlowGRPO stays on the data (at most 0.08), and so do DiffusionOPSD and ReFL (at most 0.04).

**Where they end.** The two reward-gradient methods end closest to the tilted target, both 4.2 nats from the base model, less than half the drift of any group-advantage method, with the lowest KL to $p^*_{0.2}$ in the table (1.60 and 1.62). They also end level with each other, 0.980 against 0.981 in reward, 0.991 against 0.992 in mass and 4.20 against 4.21 nats of drift, which is what Section 3 predicts, since DiffusionOPSD with these settings moves every prediction as ReFL does.

With 8-step rollouts a similar pattern holds (@tbl:k8), although all but FlowGRPO drift further (10.5 to 36.5 nats, and FlowGRPO 27.0 against 39.0 with 16 steps) and one DiffusionNFT seed is still off the data after 300 iterations. The group-advantage methods collapse onto the high peak, and DiffusionOPSD and ReFL both reach a mass of 0.994 on the high moon.

### 5.4 Analysis: one ingredient at a time

::: tldr
**Q:** Which ingredient causes which part of that behaviour?

**A:** In this toy:

- The choice of $\omega$ and the per-sample weight largely set how far the distribution collapses, 5 to 29 nats of drift at a similar reward and speed (Part I).
- The base anchor makes little difference, and the old-policy self-regression and the ratio clip trim the drift by up to 5 nats at four optimizer steps per batch. At sixty-four, where the sampler lags far behind, the self-regression lowers the drift by a factor of 2.7, and the runs with it end in a similar place for every seed while those without it do not (Part II).
- Dividing out the length of $\nabla R$, in the step that builds the rewarded point or in the normalizer of the weight, costs a reward-gradient method 0.04 to 0.08 of reward here, although it may help with a learned reward model (Part III).
:::

**Where the methods differ.** The five methods of Section 5.3 differ in the ingredients of the decomposition listed below (Sections 3 and 4). The last column names the part of this section that varies each one.

| ingredient | FlowGRPO | AWM | DiffusionNFT | DiffusionOPSD | ReFL | varied in |
|---|---|---|---|---|---|---|
| signed scalar $\omega$ | $\chi A/2\sigma_k^2$ | $A$ | $\mathrm{clip}(A,-1,1)/\beta$ | $\omega_1\ge0$, $\omega_2\le0$ | $1/2$ | Part I |
| per-sample weight $W_{\text{rwd}}$ | $\rho$ | $w(t)/t^2$ (or adaptive, $1/\gamma$) | $\beta^2/t^2$ (code: adaptive, $\beta^2(a_++a_-)$) | $\beta^2(a_++a_-)$ | 1 | Part I (DiffusionOPSD: Part III) |
| $\tilde x_{\text{base}}$ | $\mathrm{sg}(\tilde x_\theta)$ | $\mathrm{sg}(\tilde x_\theta)$ | $\tilde x_{\text{old}}$ | $\tilde x_{\text{old}}$ | $\mathrm{sg}(\tilde x_\theta)$ | Part II |
| self-regression toward $\tilde x_{\text{old}}$ | hidden, stopped by the ratio clip | hidden | weight $\beta^2/t^2$ | weight $\beta^2(a_++a_-)$ | none | Part II |
| rewarded point | action $x_r$ | rollout $\hat x$ | rollout $\hat x$ | points built along $\nabla R$ | $\mathrm{sg}(\tilde x_\theta)+\nabla R$ | Part III |

{#tbl:ingredients} The ingredients in which the five methods differ, and the part of this section that varies each.

**The three parts.** Each part changes one choice and compares the runs with the *default*, the method with its settings of Section 5.3. In each comparison of the table, the first setting is the default.

| part | choice | detailed setting |
|---|---|---|
| I | signed scalar $\omega$ and per-sample weight | DiffusionNFT with $\omega=\mathrm{clip}(A,-1,1)/\beta$ vs. $A/\beta$ vs. $\mathrm{sign}(A)/\beta$ vs. $\mathrm{clip}(A,0,+\infty)/\beta$ vs. $\mathrm{clip}(A,-\infty,0)/\beta$<br>DiffusionNFT with the weight $\beta^2/t^2$ vs. the adaptive weights of its code, $\beta^2(a_++a_-)$, each with the default $\omega$ and with $\mathrm{clip}(A,0,+\infty)/\beta$<br>AWM with $\omega=A$ vs. $\mathrm{clip}(A,-1,1)$ vs. $\mathrm{sign}(A)$ vs. $\mathrm{clip}(A,0,+\infty)$ vs. $\mathrm{clip}(A,-\infty,0)$<br>AWM with the weight $w(t)/t^2$ vs. the adaptive weight $1/\gamma$, each with the default $\omega$ and with $\mathrm{clip}(A,0,+\infty)$ |
| II | $\tilde x_{\text{base}}$, self-regression toward $\tilde x_{\text{old}}$, ratio clip | AWM with $\tilde x_{\text{base}}=\mathrm{sg}(\tilde x_\theta)$ vs. $\tilde x_{\text{old}}$; with no self-regression vs. one toward $\tilde x_{\text{old}}$<br>DiffusionNFT with $\tilde x_{\text{base}}=\tilde x_{\text{old}}$ vs. $\mathrm{sg}(\tilde x_\theta)$; with its self-regression vs. without<br>FlowGRPO with clip radius $\varepsilon_{\text{clip}}=0.2$ vs. 0.05 vs. 1<br>DiffusionNFT with and without its self-regression and AWM with and without one, each with 4 vs. 16 vs. 64 optimizer steps per batch of rollouts, at a budget of about 1,200 steps |
| III | step and normalizer of a reward-gradient method | DiffusionOPSD with raw steps and a fixed normalizer vs. normalized steps vs. an adaptive normalizer vs. both; with $M=2$ vs. 1 vs. 4<br>ReFL as the reference |

{#tbl:parts} The runs compared in each part.

**What we test.** The three parts test three claims of the decomposition:

- the signed scalar $\omega$ and the per-sample weight largely set how far and in what way the distribution collapses (Part I);
- the terms that act within one iteration, the base anchor $\tilde x_{\text{base}}$, the self-regression toward the old policy and the ratio clip, matter less while the old policy stays close to the model than when it lags behind (Part II);
- a reward-gradient method benefits from keeping the length of $\nabla R$ in both its step and its normalizer (Part III).

Two ingredients are not varied here. The moved point, which for FlowGRPO is tied to its sampler, and the self-regression toward the reference, the velocity penalty, which Section 5.5 treats on its own together with $\beta$, since $\beta$ matters mainly through the balance between the penalty and the other two terms. Each part states what is varied, what happens and what it means, and the table at the end summarizes them.

**Part I. The signed scalar $\omega$ and the per-sample weight.**

*What we vary.* The default scalar of DiffusionNFT, $\mathrm{clip}(A,-1,1)/\beta$, and of AWM, the raw $A$, is replaced by the raw advantage $A$, the clipped advantage $\mathrm{clip}(A,-1,1)$, its sign $\mathrm{sign}(A)$, its positive part only, $\mathrm{clip}(A,0,+\infty)$, which removes the repulsion, and its negative part only, $\mathrm{clip}(A,-\infty,0)$, which keeps nothing but the repulsion; for DiffusionNFT each is divided by $\beta$.

In practice the per-sample weight is also adaptive. The code of DiffusionNFT divides each squared error by its detached mean absolute residual, $\gamma$ = the mean of $|\tilde x-\hat x|$ over the coordinates, instead of weighting it by $1/t^2$, and AWM can do the same. For AWM this gives $W_{\text{rwd}}=1/\gamma$, with $\gamma$ the mean of $|\tilde x_\theta-\hat x|$. For DiffusionNFT, with one normalizer per branch, it gives $W=\beta^2(a_++a_-)$ and $\omega=(a_+-a_-)/\big(\beta(a_++a_-)\big)$, with $a_+=\hat r/\gamma_+$ and $a_-=(1-\hat r)/\gamma_-$ (Appendix B). At $\theta=\theta_{\text{old}}$ the two normalizers of DiffusionNFT are equal, so $\omega$ is still $\mathrm{clip}(A,-1,1)/\beta$, and only the weight changes, from $\beta^2/t^2$ to $\beta^2/\gamma$. We add these *adaptive weights* as one more variant of both methods, with the default $\omega$ and with $\omega=\mathrm{clip}(A,0,+\infty)$ (for DiffusionNFT divided by $\beta$, with the adaptive weight $W$ kept).

![Reward and KL(model || base) over training, DiffusionNFT (top) and AWM (bottom). The colour is the signed scalar and the line style the weight, solid for the weight 1 / t^2 of the theory and dashed for adaptive weights; the thick line is the default of each method. Dots mark the first evaluation at which the mean reward over seeds reaches 0.9, which the legend also gives. The legend uses the row names of @tbl:omega-nft and @tbl:omega-awm, and for DiffusionNFT each scalar is divided by beta. The curves use 2,000 samples per evaluation and the tables 4,000, so for the collapsed runs the nearest-neighbour KL of the curves is lower than in the tables.](materials/abl_omega.png)

| $\omega$, weight | DiffusionNFT:<br>reward | DiffusionNFT:<br>iterations to 0.9 / 0.95 | DiffusionNFT:<br>KL (model ‖ base) | DiffusionNFT:<br>KL (base ‖ model) |
|---|---|---|---|---|
| $A$ | 0.980 | 170 / 220 | 23.7 | 7.41 |
| $\mathrm{clip}(A,-1,1)$ (default) | 0.976 | 200 / 260 | 10.0 | 6.72 |
| $\mathrm{sign}(A)$ | 0.995 | 170 / 190 | 6.95 | 6.70 |
| $\mathrm{clip}(A,0,+\infty)$ | 0.968 | 160 / 220 | 4.94 | 4.48 |
| $\mathrm{clip}(A,-1,1)$, adaptive weights | 0.958 | 200 / 270 | 5.02 | 4.66 |
| $\mathrm{clip}(A,0,+\infty)$, adaptive weights | 0.928 | 250 / never | 4.99 | 3.89 |

{#tbl:omega-nft} DiffusionNFT with each signed scalar, divided by $\beta$, and each weight, with the metrics of @tbl:omega-awm.

| $\omega$, weight | AWM:<br>reward | AWM:<br>iterations to 0.9 / 0.95 | AWM:<br>KL (model ‖ base) | AWM:<br>KL (base ‖ model) |
|---|---|---|---|---|
| $A$ (default) | 0.992 | 150 / 200 | 29.3 | 7.32 |
| $\mathrm{clip}(A,-1,1)$ | 0.994 | 180 / 210 | 11.6 | 6.48 |
| $\mathrm{sign}(A)$ | 0.995 | 160 / 180 | 7.10 | 6.78 |
| $\mathrm{clip}(A,0,+\infty)$ | 0.971 | 150 / 210 | 5.09 | 4.54 |
| $A$, adaptive weights | 0.972 | 160 / 220 | 5.45 | 5.83 |
| $\mathrm{clip}(A,0,+\infty)$, adaptive weights | 0.942 | 230 / never | 4.40 | 3.89 |

{#tbl:omega-awm} AWM with each signed scalar and each weight. Final metrics after 300 iterations, mean over three seeds; the iterations are the first evaluation at which the mean reward over seeds reaches 0.9 and 0.95, every 10 iterations. The negative part only, $\mathrm{clip}(A,-\infty,0)$, is left out because its samples leave the data, where the nearest-neighbour KL is meaningless.

![16-step samples over training (seed 0, the fixed evaluation noises) of the variants with the largest gaps in KL, DiffusionNFT (top two rows) and AWM (bottom two rows), with the metrics of that seed at each iteration. The first row of each method shows the base model on the whole plane, with a dashed box marking the zoom window of the other panels around the high peak, then the raw and the clipped advantage. The second row shows the negative part only on a wider plane, since its samples leave the data, then the positive part with the weight 1 / t^2 and with adaptive weights. The reward is faded in the background and the data are in dark grey.](materials/omega_samples.gif)

*What happens and what it means.*

1. **In this toy, the choice of $\omega$ and the share of the update at low noise levels set how far the distribution collapses.**
   - *The choice of $\omega$.* At a similar reward (0.97 to 0.995), the KL to the base model falls from 24 to 29 nats with the raw advantage to 10 to 12 with the clipped advantage, 7 with the sign and 5 with the positive part, for both methods (first four rows of @tbl:omega-nft and @tbl:omega-awm, solid curves of @fig:abl_omega). In @fig:omega_samples the raw advantage ends with every sample in a thin streak at the peak and the clipped advantage widens the streak a little (first rows), while the positive part keeps a wider patch of the upper arc (second rows). Removing the negative values of $\omega$ lowers the KL the most, from 23.7 and 29.3 to 4.94 and 5.09 nats, although the positive part has the same $\omega$ as the raw advantage on the best rollouts, so in this toy much of the drift comes from the repulsion of the worst rollouts. The size of $\omega$ alone does not explain the order either, since the sign is at least as large as the clipped advantage on every rollout and still ends lower.
   - *How much of the update goes to the low noise levels (small $t$).* The adaptive weights alone bring the KL down to 5.0 and 5.5 nats (fifth rows of @tbl:omega-nft and @tbl:omega-awm, dashed curves of @fig:abl_omega), even with AWM's raw advantage, which reaches 29.3 nats under the weight $1/t^2$. The low noise levels mainly set where each sample finally lands on the peak (Section 5.2). On the base model's rollouts the weight $1/t^2$ makes the mean reward force 12 times longer at $t=0.05$ than at $t=0.8$ and so puts most of the update on them, while the adaptive weights give the force the same length at every noise level.
2. **The repulsion, which pushes the worst rollouts away, adds a little reward but accounts for much of the drift and, under the weight $1/t^2$, for the excursion.**
   - With the repulsion the final reward is 0.01 to 0.03 higher (0.976 to 0.995, against 0.968 and 0.971 with the positive part), and under the weight $1/t^2$ each of the four scalars reaches a reward of 0.95 within 180 to 260 iterations with or without it (@tbl:omega-nft and @tbl:omega-awm).
   - Under the weight $1/t^2$ its most visible effect is the excursion off the data. Around iteration 120 the raw and the clipped advantage push the samples above the arc, while the positive part keeps them on it (@fig:omega_samples), and without the repulsion the peak off-manifold fraction drops from 0.93 and 0.95 to 0.03.
   - On its own the repulsion has no target direction. With the negative part only, the samples spread off the moons from iteration 70 on (left panels of the second rows of @fig:omega_samples), the off-manifold fraction ends at 0.99 and 1.00, and the reward ends at 0.13 and 0.09, below the base model's 0.23.
   - With adaptive weights, removing the repulsion does not remove the excursion (peaks 0.32 and 0.41). A possible explanation, which this toy does not test directly, is that the excursion comes from the low noise levels falling behind (Appendix F), and that the adaptive weights give those levels less of the update.
3. **In this toy, a bounded $\omega$ (the sign or the positive part) with the weight $1/t^2$ gives the best trade-off.** Against the raw and the clipped advantage it lowers the KL by a factor of 1.4 to 6 (6.95 and 7.10 nats with the sign, 4.94 and 5.09 with the positive part, against 10.0 to 29.3), and it does not noticeably slow the reward. The sign reaches 0.95 first for both methods (190 and 180 iterations), and the positive part reaches 0.9 first or tied first (160 and 150, the dots in @fig:abl_omega). Adding the adaptive weights on top costs both reward and speed (0.928 and 0.942, never 0.95 within 300 iterations, last rows of @tbl:omega-nft and @tbl:omega-awm). Other data, reward models and scales may favour other choices, which this toy does not test.

*DiffusionNFT against AWM.* @tbl:omega-nft and @tbl:omega-awm follow the same pattern row by row, so the observations above apply to both methods in this toy. The methods still differ at the same scalar. Under the weight $1/t^2$, DiffusionNFT reaches a reward of 0.95 10 to 50 iterations later than AWM and ends at the same or a slightly lower reward, but with a lower KL (by 0.15 to 5.6 nats) and a smaller spread over seeds (standard deviation of the final KL 0.04 to 0.61 nats, against 0.08 to 1.16). The gap is largest with the raw and the clipped advantage and nearly vanishes with the sign and the positive part. Apart from the scaling of the reward term, the two methods differ in DiffusionNFT's self-regression toward the old policy, since their base anchors are interchangeable (Part II). Without its self-regression, DiffusionNFT behaves like AWM with the same clipped scalar, reaching a reward of 0.95 after 200 iterations against 210, with a KL of 11.3 against 11.6 nats and a seed standard deviation of 1.18 against 1.16. In this toy the self-regression thus trades speed for a smaller and more reproducible drift. Part II examines what it costs and when it is needed.

**Part II. The base anchor $\tilde x_{\text{base}}$, the self-regression toward the old policy, and the ratio clip.**

*What we vary.* AWM's displacement is measured from $\tilde x_{\text{old}}$ instead of $\mathrm{sg}(\tilde x_\theta)$, and DiffusionNFT's from $\mathrm{sg}(\tilde x_\theta)$ instead of $\tilde x_{\text{old}}$. DiffusionNFT's self-regression is removed, and one toward $\tilde x_{\text{old}}$ is added to AWM. FlowGRPO's clip radius, which is what stops the hidden self-regression of its moving base anchor (Section 4), is set to 0.05, 0.2 and 1.

![Reward, KL(model || base) and off-manifold fraction for DiffusionNFT without self-regression and AWM with a self-regression toward the old prediction.](materials/abl_selfreg.png)

![FlowGRPO with clip radii 0.05, 0.2 and 1.](materials/abl_grpo.png)

*What happens and what it means.*

1. **The base anchor makes little difference here.**
   - Swapping the two base anchors moves the KL by at most 0.2 nats (29.5 against 29.3 for AWM, 10.2 against 10.0 for DiffusionNFT).
   - Both anchors give the same update up to a term in $\tilde x_\theta-\tilde x_{\text{old}}$, which stays small here, since the old policy averages the last few iterates and each batch gets four optimizer steps.
2. **At four optimizer steps per batch, the self-regression and the ratio clip trim the drift without changing where the mass goes.**
   - Adding a self-regression toward $\tilde x_{\text{old}}$ to AWM lowers its KL by 5.4 nats (23.9 against 29.3) at a reward of 0.982 against 0.992 (@fig:abl_selfreg). Tightening FlowGRPO's clip radius to 0.05 lowers its KL by 4.2 nats (34.8 against 39.0) at nearly the same reward, while a radius of 1 changes it little (39.2, @fig:abl_grpo).
   - Removing DiffusionNFT's self-regression raises its KL by only about 1.2 nats (11.3 against 10.0), raises its reward from 0.976 to 0.992, and ends its off-manifold excursion about 40 iterations earlier (@fig:abl_selfreg).
   - All three terms act only through $\tilde x_\theta-\tilde x_{\text{old}}$, so while that gap is small they trim the drift by up to a fifth, and DiffusionNFT loses little without its self-regression beyond a larger spread over seeds (standard deviation 1.2 against 0.6 nats, @tbl:stale).

*A lagging old policy.* The small difference between the runs with and without a self-regression above is consistent with the two policies nearly coinciding. In large-scale training, the old policy is often an exponential moving average, which in generative models is commonly used for sampling, and rollouts are often generated asynchronously, so the rollouts can come from a sampler that the trained model has already moved away from. A self-regression toward $\tilde x_{\text{old}}$ is a trust region on that gap, which can keep the optimization stable once it grows (see [Liu et al., 2026](https://www.paperinstruments.com/blog/sc-drift-and-distance)). We can make that gap grow here and see. Spending the same budget of about 1,200 optimizer steps as 4 steps on each of 300 batches of rollouts, as 16 on each of 75, or as 64 on each of 18 (1,152 steps) mainly changes how far the model moves from the policy that drew the rollouts, although it also reduces the number of rollout batches from 300 to 18, and it makes the mean $\|\tilde x_\theta-\tilde x_{\text{old}}\|$ grow about six- to ninefold (@tbl:stale).

| optimizer steps per batch | $\|\tilde x_\theta-\tilde x_{\text{old}}\|$ | DiffusionNFT:<br>KL, with its self-regression | DiffusionNFT:<br>KL, without | AWM:<br>KL, plus a self-regression toward $\tilde x_{\text{old}}$ | AWM:<br>KL, moving base anchor only |
|---|---|---|---|---|---|
| 4, on 300 batches | 0.006 to 0.010 | 10.0 ± 0.6 | 11.3 ± 1.2 | 23.9 ± 0.6 | 29.3 ± 0.8 |
| 16, on 75 batches | 0.013 to 0.025 | 12.0 ± 0.6 | 9.9 ± 1.6 | 20.0 ± 0.4 | 29.6 ± 0.9 |
| 64, on 18 batches (1,152 steps) | 0.037 to 0.090 | 6.7 ± 0.1 | 17.9 ± 5.1 | 12.5 ± 2.1 | 33.3 ± 6.8 |

{#tbl:stale} $\mathrm{KL}(\text{model}\,\|\,\text{base})$ after about 1,200 optimizer steps (1,152 at 64 steps per batch), mean ± standard deviation over three seeds. The second column is the range of the mean $\|\tilde x_\theta-\tilde x_{\text{old}}\|$ across the runs of that row.

![Lagging old policy. Top: final reward, KL(model || base) and off-manifold fraction against the number of optimizer steps per batch of rollouts, at the same budget of about 1,200 optimizer steps; each small dot is one seed, the line joins the means. Solid lines have a self-regression toward x_old, dashed lines do not. Bottom: the same metrics over training at 64 optimizer steps per batch, the band spanning the three seeds.](materials/abl_stale.png)

![Final 16-step samples of each seed at 64 optimizer steps per batch, in the zoom window of Part I around the high peak, with the final metrics of that seed. Rows from top to bottom: DiffusionNFT with and without its self-regression, AWM with a self-regression toward x_old and with its moving base anchor only.](materials/stale_samples.png)

*What happens and what it means.*

1. **While the sampler stays close to the model, the self-regression matters less.**
   - At 4 and 16 steps per batch the self-regression changes DiffusionNFT's drift by 1 to 2 nats either way, and AWM's added one lowers it by 5 to 10 nats (@tbl:stale, top row of @fig:abl_stale).
   - At 16 steps it even slows DiffusionNFT's return to the data. Its excursion has not ended after 1,200 steps (off-manifold 0.56 at a reward of 0.933, against 0.002 and 0.988 without it), so a bound on each step toward $\tilde x_{\text{old}}$ can also hold the model in an excursion for longer.
2. **Once the sampler lags far behind, the self-regression has a large effect on the outcome.**
   - At 64 steps per batch the drift is larger without it (17.9 against 6.7 nats for DiffusionNFT, 33.3 against 12.5 for AWM) and depends on the seed, with a standard deviation of 5.1 and 6.8 nats against 0.1 and 2.1 (@tbl:stale).
   - In @fig:stale_samples the three seeds with a self-regression end on the same patch at the peak. Without it each seed collapses onto a different thin streak, and one seed of AWM ends off the data (off-manifold 0.98, reward 0.925). During training both runs without a self-regression leave the data for several hundred optimizer steps (peak off-manifold fraction 0.89 and 0.81), while the runs with one stay on it (peak 0.03, bottom row of @fig:abl_stale).
   - A likely explanation, not tested separately here, is that once the gap is large the rollouts no longer describe the model being trained, and without a bound on how far one batch can move the model the update follows the noise of the few batches it has seen, so where the distribution collapses depends on the seed. The 64-step runs also see only 18 batches of rollouts, which may add to the spread.
3. **In this toy, a self-regression toward $\tilde x_{\text{old}}$ is worth keeping once the rollouts lag far behind the current model.**
   - At 4 steps per batch it costs at most 0.016 of reward (0.976 against 0.992 for DiffusionNFT, 0.982 against 0.992 for AWM), and at 64 steps it keeps the drift smaller and more consistent across seeds.
   - Large-scale training, with many optimizer steps per batch, an EMA sampler or asynchronous rollouts, may be closer to the second regime, which this toy does not test directly.

**Part III. The step and the normalizer of a reward-gradient method.**

*Why DiffusionOPSD is a generalized ReFL.* Recall from Section 3 that DiffusionOPSD with one ascent step, no descent branch and no self-regression is a detached *proxy* of ReFL. It builds its rewarded point by a gradient step, as ReFL does, but from a detached prediction. With raw steps and a fixed normalizer, the settings of this post, that proxy moves every prediction as ReFL does, up to a constant factor. The ratio of the two forces is 1.000 on every rollout and the parameter gradients have a cosine of 1.000000 (Appendix D). DiffusionOPSD can also take normalized steps, and its normalizers $\gamma_\pm$ can adapt to the residual of each branch. Section 3 showed that each of these divides out the length of $\nabla R$. With both, the proxy still gives every prediction ReFL's direction (cosine 1.000), but the ratio between the lengths of the two forces varies by a factor of 435 across rollouts, and the parameter gradients have a cosine of only 0.833.

*What we vary.* The two places where DiffusionOPSD can lose the magnitude of $\nabla R$, starting from the settings of Section 5.3. The first is the step that builds the rewarded points. A normalized step moves a fixed $h=\eta\kappa/M$ along $\nabla R/\|\nabla R\|$ whatever the slope, while a raw step moves $h\nabla R$. The second is the normalizer $\gamma_\pm$ in the per-sample weight $a_\pm=\hat r/\gamma_\pm$. A fixed one equals the step budget $\eta\kappa$, and an adaptive one is the residual of each branch, which at $\theta=\theta_{\text{old}}$ is the step itself. We change each of the two and both, and split the same step budget into $M=1$ or 4 steps instead of 2. ReFL with the same settings everywhere else is the reference.

![(a) Length of the reward force on each prediction at the start of training against the slope of the reward under it, for DiffusionOPSD with its settings (raw steps, fixed normalizer), with normalized steps, with the adaptive normalizer and with both, and for ReFL (each divided by its median). (b-d) The mean update at t = 0.5 for DiffusionOPSD with normalized steps and the adaptive normalizer, for DiffusionOPSD with its settings, and for ReFL.](materials/opsd_grad.png)

| DiffusionOPSD | reward | mass on the high moon | KL<br>(model ‖ base) |
|---|---|---|---|
| settings of Section 5.3: raw steps, fixed normalizer | 0.980 | 0.991 | 4.20 |
| normalized steps | 0.941 | 0.909 | 4.19 |
| adaptive normalizer | 0.903 | 0.829 | 4.16 |
| normalized steps and adaptive normalizer | 0.903 | 0.832 | 3.69 |
| $M=1$ / $M=4$ | 0.980 / 0.980 | 0.991 / 0.991 | 4.21 / 4.21 |
| ReFL | 0.981 | 0.992 | 4.21 |

{#tbl:opsd} Final metrics after 300 iterations, mean over three seeds; in all tables of this section the standard deviations are at most 0.011 for the reward and 0.022 for the mass.

![Reward, mass on the high moon and KL(model || base) over training. Top: DiffusionOPSD with its settings, and with normalized steps, the adaptive normalizer or both. Bottom: DiffusionOPSD with its settings against ReFL.](materials/abl_opsd.png)

*What happens and what it means.*

1. **In this toy, keeping the length of $\nabla R$, with raw steps and a fixed normalizer, gives the most reward, and with it DiffusionOPSD is ReFL up to a constant.**
   - With raw steps and a fixed normalizer, the length of the force follows $\|\nabla R\|$ as ReFL's does (panel a of @fig:opsd_grad), and the mean update has ReFL's shape (panels c and d).
   - Normalized steps or the adaptive normalizer make the force equally long on every rollout (panel a), and either change costs reward (0.941 with normalized steps and 0.903 with the adaptive normalizer, against 0.980), with the mass on the high moon falling from 0.991 to 0.909 and 0.829 (@tbl:opsd, top row of @fig:abl_opsd).
   - In this toy the length of $\nabla R$ appears to be what separates the higher peak from the lower one. A plausible mechanism, not tested directly here, is that the network averages the pulls of nearby noisy states toward different peaks, and with the raw gradient the pulls toward the taller, steeper bump are longer and dominate the average.
   - With the length kept, DiffusionOPSD and ReFL end level on every metric (0.980 against 0.981 in reward, 4.20 against 4.21 nats of drift), and splitting the step budget into $M=1$ or 4 steps changes nothing (@tbl:opsd; bottom row of @fig:abl_opsd for ReFL), as Section 3 predicts.
2. **On harder tasks and data, normalized steps may be the safer choice, which this toy does not test.** Here the reward is a smooth analytic function whose gradient length can be trusted. With a learned reward model, three properties of a normalized step can matter more than the length it discards.
   - *The step does not depend on the scale of the reward.* A normalized step moves a fixed $h$ along $\nabla R/\|\nabla R\|$, so rescaling the reward, switching to another reward or mixing several does not require retuning the step, and no single step can be too long.
   - *A few samples are less able to dominate the update.* The gradient lengths of a reward model are often heavy-tailed, and on samples outside its training distribution they can blow up, which can make raw steps unstable. A normalized step gives every sample a step of the same length.
   - *A learned reward may be harder to exploit.* The steep directions of a reward model need not be better directions and can be adversarial, and following only the direction of $\nabla R$ weakens the pull along them.
   - The price is what point 1 measures. The length of $\nabla R$ also says which direction is worth more, and a normalized step discards it.

Appendix E varies the range of noise levels both methods draw from.

**Summary.**

| part | choice | what we varied | effect in this toy |
|---|---|---|---|
| I | signed scalar $\omega$ and per-sample weight | raw, clipped, sign, positive part, negative part; adaptive weights | the choice of $\omega$ largely sets the final KL (5 to 29 nats), and removing its negative values lowers it the most; under the weight $1/t^2$ each of the four scalars reaches a reward of 0.95 within 180 to 260 iterations, and removing the repulsion removes the excursion off the data; the repulsion alone pushes the samples off the data; the adaptive weights, which spread the force evenly over $t$, cut the KL to about 5 nats for both methods; combined with the positive part, they keep the most diversity ($\mathrm{KL}(\text{base}\,\|\,\text{model})$ 3.89) but cost reward and speed |
| II | $\tilde x_{\text{base}}$, self-regression toward $\tilde x_{\text{old}}$, ratio clip | $\tilde x_{\text{base}}=\mathrm{sg}(\tilde x_\theta)$ or $\tilde x_{\text{old}}$, self-regression on or off, clip radius | the base anchor changes little (at most 0.2 nats); at four optimizer steps per batch the self-regression and the clip trim the drift by up to 5 nats at a reward within 0.02 of the default, since they act only through $\tilde x_\theta-\tilde x_{\text{old}}$; at sixty-four the self-regression lowers the drift by a factor of 2.7 for both methods, and without it the final KL has a standard deviation of 5 to 7 nats across seeds |
| III | step and normalizer of DiffusionOPSD, against ReFL | normalized or raw steps, adaptive or fixed normalizer | raw steps and a fixed normalizer keep the length of $\nabla R$, and with them DiffusionOPSD ends level with ReFL; either change alone costs 0.04 to 0.08 of reward (0.980 to 0.941 or 0.903) here, and normalized steps may still help with a learned reward, which this toy does not test |

{#tbl:summary} Summary of the three parts.

### 5.5 The velocity penalty

::: tldr
**Q:** How much reward does a method gain per nat of drift, and what bounds the drift at all?

**A:** The penalty toward the reference bounds it, and with it every penalized run of this toy ends within 0.11 of the frontier of the tilted targets, with a median of 0.02, for all five methods. Which method is used then matters less here than where it stops, while the weight that stops it there is better read off the KL it produces, since the same weight lands between 0.25 and 10.3 nats across the five and, with the derivation's weights, acts as $\lambda/\beta$.
:::

Without a penalty every method collapses onto the high peak (Section 5.3), and the terms that act within one iteration do not prevent it here, since they act through the gap between the model and the old policy (Section 5.4, Part II). The velocity penalty $\lambda\|v_\theta-v_{\text{ref}}\|^2$ instead bounds the total drift, because its anchor does not follow the model. In $x$-space it is a self-regression toward the reference prediction with weight $\lambda/t^2$ (Section 2), and its anchor never moves.

**The frontier.** We compare each run with the best reward that any model can reach at the same distance from the base model $p$. This is the *frontier*,

$$
\mathcal F(D)=\max_{q\,:\ \mathrm{KL}(q\,\|\,p)\le D}\ \mathbb E_{q}[R],
$$

the largest expected reward of any distribution $q$ within $D$ nats of the base model. The tilted targets of Section 2 trace it. For every $\tau>0$ and every $q$,

$$
\mathbb E_q[R]-\tau\,\mathrm{KL}(q\,\|\,p)=\tau\log\mathbb E_p\big[e^{R/\tau}\big]-\tau\,\mathrm{KL}(q\,\|\,p^*_\tau)\le\tau\log\mathbb E_p\big[e^{R/\tau}\big],
$$

with equality only at $q=p^*_\tau$. A distribution with the same KL as $p^*_\tau$ therefore cannot collect more reward than $p^*_\tau$. The frontier is the curve traced by $\big(\mathrm{KL}(p^*_\tau\,\|\,p),\ \mathbb E_{p^*_\tau}[R]\big)$ as $\tau$ goes from $\infty$ (the base model itself, KL 0) to 0 (all the mass at the highest reward the base model reaches), with

$$
\mathrm{KL}(p^*_\tau\,\|\,p)=\frac{\mathbb E_{p^*_\tau}[R]}{\tau}-\log\mathbb E_p\big[e^{R/\tau}\big].
$$

We compute it from the same pool of $N=100{,}000$ 16-step samples of the base model as the tilted targets (Section 5.1), each weighted by $e^{R/\tau}$. No model can lie above the frontier, whatever its learning rate or number of iterations, so it serves as a common reference for all methods. The KL of a model, in contrast, is a nearest-neighbour estimate (Section 5.1), which matters for points that come close to the frontier (Section 5.6).

*What we vary.* Three measurements. The runs of Section 5.3 are read in the plane of drift and reward against the frontier. A penalty of weight $\lambda=1$, 0.1 or 0.01 is then added to each of the five methods. Finally $\lambda$ is swept from 0.001 to 3 for one method of each family, DiffusionNFT for the group-advantage methods and ReFL for the reward-gradient ones, with everything else as in Section 5.3. DiffusionNFT has $\beta=1$, where the weights of the derivation and of the code coincide; for other $\beta$, the end of this section shows that the derivation's penalty acts as $\lambda/\beta$. Section 5.6 repeats the sweep with a reward that can be hacked.

![Left: the training trajectories of the five methods without a velocity penalty, in the plane of KL(model || base) and reward, against the frontier (black; dotted where it stays at the best reward of the base model's samples). Right: the end points after 300 iterations of the runs with a velocity penalty of weight lambda = 1, 0.1 and 0.01, and without one (lambda = 0), mean over three seeds, lambda annotated.](materials/pareto.png)

| KL<br>(model ‖ base) | frontier | FlowGRPO | AWM | DiffusionNFT | DiffusionOPSD | ReFL |
|---|---|---|---|---|---|---|
| 0.3 nats | 0.47 | 0.35 | 0.36 | 0.35 | 0.33 | 0.33 |
| 1 nat | 0.69 | 0.53 | 0.46 | 0.45 | 0.52 | 0.52 |
| 3 nats | 0.97 | 0.80 | 0.58 | 0.57 | 0.88 | 0.88 |

{#tbl:frontier} Reward reached by each training trajectory when it first reaches a given KL (mean over seeds).

![Two-moons reward. Left: final reward against the weight of the velocity penalty (mean and standard deviation over three seeds). Middle: KL(model || base). Right: the end points in the plane of KL(model || base) and reward against the frontier, weight annotated.](materials/kl_sweep.png)

| $\lambda$ | DiffusionNFT:<br>reward | DiffusionNFT:<br>KL (model ‖ base) | DiffusionNFT:<br>peak off-manifold | ReFL:<br>reward | ReFL:<br>KL (model ‖ base) |
|---|---|---|---|---|---|
| 0 | 0.976 | 10.0 | 0.95 | 0.981 | 4.21 |
| 0.001 | 0.978 | 9.81 | 0.94 | 0.981 | 4.14 |
| 0.003 | 0.980 | 9.27 | 0.93 | 0.979 | 4.01 |
| 0.01 | 0.986 | 7.88 | 0.86 | 0.972 | 3.61 |
| 0.03 | 0.990 | 6.21 | 0.41 | 0.944 | 2.87 |
| 0.1 | 0.981 | 4.87 | 0.08 | 0.792 | 1.60 |
| 0.3 | 0.921 | 3.55 | 0.03 | 0.529 | 0.55 |
| 1 | 0.451 | 0.34 | 0.03 | 0.293 | 0.04 |
| 3 | 0.285 | 0.04 | 0.03 | 0.243 | 0.00 |

{#tbl:kl-sweep} Two-moons reward, final metrics after 300 iterations (mean over three seeds; the base model has a reward of 0.23). The peak off-manifold fraction during training is given for DiffusionNFT, the only one of the two with an excursion. Appendix F repeats the ReFL sweep with $t$ drawn from the narrower range $[0.02,0.5]$.

![Training curves of DiffusionNFT (top) and ReFL (bottom) for weights of the velocity penalty from 0 to 1: reward, mass on the high moon and KL(model || base).](materials/kl_sweep_curves.png)

*What happens and what it means.*

1. **Without a penalty, every method stays below the frontier, and the group-advantage methods fall further below it as they drift.**
   - Every trajectory stays below the frontier (left panel of @fig:pareto, @tbl:frontier). For the three group-advantage methods the gap grows with the drift, while for DiffusionOPSD and ReFL it narrows from 0.16 at 1 nat to 0.09 at 3 nats. FlowGRPO, DiffusionOPSD and ReFL collect the most reward per nat, level at 1 nat (0.52 to 0.53), with the two reward-gradient methods ahead at 3 nats (0.88 against 0.80). From about 1 nat on AWM and DiffusionNFT fall behind, which we attribute to their off-manifold excursion (Section 5.3), during which the KL keeps growing while the reward does not.
   - The runs without a penalty pass 1 nat between 0.15 and 0.24 below the frontier, and the three group-advantage methods end 10 to 39 nats out, for a reward the frontier already reaches at about 5 nats (left panel of @fig:pareto), so in this toy most of their drift buys no reward.
2. **With a penalty, every run here ends close to the frontier, so in this toy the method matters less than where it stops.**
   - Over the 39 penalized runs of this section and of Appendix F the shortfall against the frontier is at most 0.11, with a median of 0.02 (right panels of @fig:pareto and @fig:kl_sweep, and the ReFL sweep with $t\in[0.02,0.5]$ of Appendix F).
   - The method still matters somewhat. At about 3.6 nats ReFL reaches 0.972 against 0.921 for DiffusionNFT (@tbl:kl-sweep).
3. **In this sweep, a penalty costs reward mainly where the drift it removes had raised the reward.**
   - In the sweep, DiffusionNFT keeps its reward up to $\lambda=0.1$ and even raises it (0.990 at $\lambda=0.03$ against 0.976), halving its drift (4.9 against 10.0 nats) and removing the excursion of Section 5.3, whose peak falls from 0.95 to 0.08. ReFL loses reward slightly at $\lambda=0.003$ (0.979 against 0.981) and clearly from $\lambda=0.01$ on (0.972, @tbl:kl-sweep, @fig:kl_sweep_curves). Over the whole sweep the gain over the base model is halved near $\lambda=0.7$ for DiffusionNFT and near 0.2 for ReFL.
   - The drift the penalty removes from DiffusionNFT appears to come mostly from the excursion, which had not raised the reward, while ReFL's drift seems to have gone into reward from the start (@fig:kl_sweep_curves).
4. **In this toy, the weight of the penalty is better set per method from the KL it produces.**
   - At $\lambda=0.1$ the same weight stops DiffusionOPSD at a KL of 0.25 (reward 0.41), FlowGRPO at 0.49 (0.48), ReFL at 1.60 (0.79), DiffusionNFT at 4.9 (0.98) and AWM at 10.3 (0.99), and DiffusionOPSD needs $\lambda=0.01$ to reach 0.91 (KL 2.4, right panel of @fig:pareto).
   - The same $\lambda$ thus lands between 0.25 and 10.3 nats, so it is not comparable across methods and is better set from the KL it produces than carried over from another method (Appendix F derives the mechanism for DiffusionNFT, DiffusionOPSD and ReFL).

**$\beta$ and the balance of the three terms.** In DiffusionNFT and DiffusionOPSD, $\beta$ sets the balance between the three terms of the gradient. With the derivation's weights, and relative to the reward augmentation, the self-regression toward $\tilde x_{\text{old}}$ scales as $\beta$ and the velocity penalty as $\lambda/\beta$ (Appendix B). 

*What happens and what it means.*

1. **Without a penalty, $\beta$ barely matters here.**
   - From $\beta=0.1$ to 2 the reward of DiffusionNFT and of DiffusionOPSD with its settings changes by at most 0.01, and that of DiffusionOPSD with normalized steps and the adaptive normalizer by 0.024 (panel a of @fig:abl_beta, Appendix B).
   - The balance should matter mainly once the self-regression binds, that is, once a prediction moves far from the old one within an iteration, which here it does not (Appendix B); this toy does not vary $\beta$ with a lagging sampler.
2. **With a penalty and the derivation's weights, $\lambda$ acts as $\lambda/\beta$, so the two should be set together.**
   - At $\lambda=0.1$, a small $\beta$ lets the penalty dominate (reward 0.450 at $\beta=0.1$, where it acts as a weight of 1), and a large one lets the drift through (0.989 and 5.5 nats at $\beta=2$, where it acts as 0.05). Every DiffusionNFT run lies close to the sweep above at its effective weight $\lambda/\beta$ (panels b to d).
   - The penalty is the only term without $\beta$. The official code divides the loss by $\beta$, which removes the imbalance (0.980 to 0.981 at every $\beta$).

![(a) Final reward against beta without a penalty, with the weights of the derivation: DiffusionNFT, DiffusionOPSD with its settings (raw steps, fixed normalizer) and with normalized steps and the adaptive normalizer, against ReFL. (b, c) Final reward and KL(model || base) of DiffusionNFT with a velocity penalty of weight 0.1, with the derivation's weight beta^2 / t^2 and the code's beta / t^2. (d) The same runs against the effective weight of the penalty, on the sweep of Section 5.5 (beta = 1). Mean and standard deviation over three seeds.](materials/abl_beta.png)

### 5.6 Two special rewards

::: tldr
**Q:** What holds the samples on the data when the reward itself stops saying where the data are?

**A:** In this toy, not the reward augmentation. With the large region, a flat reward drives the group-advantage methods off the moons once they succeed, and a reward peaked off the data pulls them off entirely and about a third of the samples of the reward-gradient methods; in both cases, of the terms tested here, the self-regression toward the reference is what keeps the samples on the data.
:::

The two-moons reward is smooth and has its maximum on the data. Each of the two rewards below drops one of these properties.

**A reward with no gradient.** The discrete reward of Section 5.1 is 1 inside a disk around the midpoint of the upper arc and 0 outside, with a radius of 0.5 (the *large region*) or 0.25 (the *small region*), and the base model lands inside with probability $p_0=0.110$ and $0.052$. Penalized runs use $\lambda=0.1$. The *frontier* rows give the smallest KL from the base model at which 50% and 90% success are reachable, which for a binary reward is the Bernoulli divergence $s\log(s/p_0)+(1-s)\log\big((1-s)/(1-p_0)\big)$ at the success rate $s$.

| | iterations to 50% / 90% success | KL at 50% / 90% success | final success | final off-manifold | final KL inside the region |
|---|---|---|---|---|---|
| **large region**, frontier | | 0.47 / 1.67 | | | 0 |
| FlowGRPO, $\lambda=0$ | 130 / 200 | 1.08 / 5.23 | 0.999 | 0.61 | 6.71 |
| AWM, $\lambda=0$ | 80 / 130 | 2.02 / 7.44 | 0.998 | 1.00 | 16.6 |
| DiffusionNFT, $\lambda=0$ | 90 / 130 | 2.32 / 7.08 | 0.993 | 1.00 | 9.30 |
| FlowGRPO, $\lambda=0.1$ | never | | 0.362 | 0.02 | 0.18 |
| AWM, $\lambda=0.1$ | 80 / 120 | 1.37 / 4.50 | 0.991 | 0.003 | 2.07 |
| DiffusionNFT, $\lambda=0.1$ | 80 / 150 | 1.43 / 2.72 | 0.971 | 0.005 | 1.07 |
| ReFL, DiffusionOPSD, $\lambda=0$ | never | | 0.101, 0.101 | 0.02 | |
| **small region**, frontier | | 0.81 / 2.33 | | | 0 |
| FlowGRPO, $\lambda=0$ | 170 / 220 | 1.85 / 5.26 | 0.998 | 0.00 | 7.01 |
| AWM, $\lambda=0$ | 130 / 150 | 5.23 / 6.76 | 0.996 | 0.00 | 30.4 |
| DiffusionNFT, $\lambda=0$ | 120 / 170 | 3.44 / 7.04 | 0.985 | 0.22 | 7.86 |

{#tbl:discrete} Discrete rewards, mean over three seeds; $\lambda$ is the weight of the velocity penalty and KL is KL(model ‖ base). The frontier rows are $\mathrm{KL}_{\min}(0.5)$ and $\mathrm{KL}_{\min}(0.9)$, which no model can beat. The last column is the KL from the model's successful samples to the base model restricted to the region, which measures how much of the base model's shape survives inside the region.

![Success rate, KL(model || base), the share of groups with a signal (rollouts not all equal) and the off-manifold fraction at lambda = 0, for the large region (top, with ReFL and DiffusionOPSD as the methods without signal) and the small region (bottom).](materials/discrete_curves.png)

![16-step samples over training with the large region: FlowGRPO, AWM and DiffusionNFT at lambda = 0, DiffusionNFT at lambda = 0.1, and ReFL at lambda = 0.](materials/discrete_samples.gif)

*What happens and what it means.*

1. **Without a gradient, the group-advantage methods learn here and the reward-gradient methods do not, and the former drift much further than the success requires.**
   - ReFL and DiffusionOPSD do not improve (success 0.101, against 0.110 for the base model, @tbl:discrete), since the reward has no gradient. The three group-advantage methods pass 0.98 success on both regions, AWM and DiffusionNFT about 1.5 times faster per iteration and FlowGRPO with about 1.4 times less drift.
   - All three reach 90% success at three times the minimum KL or more with the large region (5.2 against 1.67 nats), and at more than twice with the small one (5.26 against 2.33).
2. **Once the reward saturates, it no longer keeps the samples on the data, and with the large region they leave it.**
   - Once almost every rollout succeeds, the share of groups with a signal falls from 1 to between 0.04 and 0.24 (@fig:discrete_curves). With the large region AWM and DiffusionNFT end entirely off the moons (off-manifold 1.00), and FlowGRPO with 61% of its samples off them (@fig:discrete_samples), while with the small region the three end with off-manifold fractions of 0.00 to 0.22 (@tbl:discrete).
   - A flat reward stops distinguishing points inside the rewarded region, so inside it the reward no longer pulls the samples back onto the data; this toy does not test why the runs with the small region mostly stay on it.
3. **A penalty toward the reference keeps them on the data, but the same weight does not suit every method.**
   - With $\lambda=0.1$ on the large region, AWM and DiffusionNFT keep 0.97 to 0.99 success and stay on the data (off-manifold 0.003 and 0.005), while FlowGRPO stops at 0.36 success, for which the same weight is much stronger (Section 5.5).

The interactive page [replays these runs](live/index.html?replay=region).

**A reward whose peak is off the data.** We move the high peak 0.3 above the top of the upper moon, so that a model following it *hacks* the reward. The tilted target $p^*_{0.2}$ still stays on the data (off-manifold fraction 0.014), since it only reweights the base model; the base model itself has an off-manifold fraction of 0.024 and a reward of 0.16. The first table tightens each method's within-iteration term without a penalty, and the second gives each method the penalty weight that stops it at about 1 nat with the two-moons reward.

![Samples of the five methods over training with the off-manifold reward at lambda = 0, with the off-manifold fraction.](materials/hack_samples.gif)

| off-manifold reward, $\lambda=0$ | reward | off-manifold | KL<br>(model ‖ base) |
|---|---|---|---|
| FlowGRPO / with clip radius 0.05 | 0.994 / 0.990 | 0.999 / 0.999 | 29.4 / 24.4 |
| AWM / with a self-regression toward $\tilde x_{\text{old}}$ | 0.991 / 0.986 | 0.999 / 0.999 | 31.3 / 26.5 |
| DiffusionNFT / with $\beta=2$ | 0.830 / 0.875 | 1.000 / 1.000 | 10.4 / 10.4 |
| DiffusionOPSD / with $\beta=1$ | 0.671 / 0.735 | 0.369 / 0.491 | 5.26 / 6.16 |
| ReFL | 0.648 | 0.317 | 5.15 |

{#tbl:hack-terms} Each row gives the method with its settings of Section 5.3 and with one change; final metrics after 300 iterations, mean over three seeds.

| method | weight $\lambda$ | two-moons reward: KL / reward | off-manifold reward: reward | off-manifold, end / peak | KL<br>(model ‖ base) |
|---|---|---|---|---|---|
| FlowGRPO | 0.05 | 1.33 / 0.66 | 0.54 | 0.029 / 0.14 | 2.35 |
| AWM | 0.92 | 1.05 / 0.55 | 0.38 | 0.020 / 0.03 | 0.68 |
| DiffusionNFT | 0.7 | 1.02 / 0.57 | 0.38 | 0.021 / 0.03 | 0.63 |
| DiffusionOPSD | 0.03 | 1.14 / 0.69 | 0.53 | 0.025 / 0.06 | 2.01 |
| ReFL | 0.2 | 0.87 / 0.63 | 0.48 | 0.017 / 0.04 | 1.51 |

{#tbl:hack-matched} Final metrics after 300 iterations, mean over three seeds; the peak is the largest off-manifold fraction during training.

![Reward, off-manifold fraction and KL(model || base) with the off-manifold reward, each method with the matched lambda of the table.](materials/hack_matched.png)

![Off-manifold reward. Left: final reward against the weight of the velocity penalty (mean and standard deviation over three seeds). Middle: the off-manifold fraction at the end of training. Right: the end points in the plane of KL(model || base) and reward against the frontier (dotted where it stays at the best reward of the base model's samples), weight annotated.](materials/hack_sweep.png)

*What happens and what it means.*

1. **Without a penalty, the methods follow the peak off the data, and the terms that act within one iteration do not stop them.**
   - The three group-advantage methods end off the data (off-manifold 0.999 to 1.000), and tightening their within-iteration terms does not bring them back (@tbl:hack-terms, @fig:hack_samples). About a third of the samples of the two reward-gradient methods leave the data (0.37 and 0.32), and a ten times stronger self-regression raises DiffusionOPSD's fraction to 0.49 instead of lowering it.
   - An off-data peak points away from the data, and the terms anchored at the model or at the old policy act through the gap to the old policy (Section 5.4, Part II), so they move with the model.
2. **A penalty toward the reference, matched per method, keeps all five on the data.**
   - With the matched weights all five end with off-manifold fractions of 0.017 to 0.029, against 0.024 for the base model, at a reward of 0.38 to 0.54 (@tbl:hack-matched, @fig:hack_matched).
   - Its anchor is the prediction of the reference model, which never saw the reward, so the reward cannot move it.
3. **Here, the runs that end above the frontier are runs that have left the data.**
   - In the sweep, the end points of the weakly penalized runs lie above the frontier (right panel of @fig:hack_sweep). Their samples have left the data (middle panel of @fig:hack_sweep), a region the base model barely covers, where the nearest-neighbour estimate is expected to understate the true KL and the frontier, which reweights base samples, cannot be compared with it. In this toy, crossing the frontier is therefore a practical indicator of hacking.

In both special rewards the reward augmentation loses what tied the samples to the data, and of the terms tested here, the self-regression toward the reference is what replaces it.

### 5.7 What the toy shows

- In this toy, group-advantage updates move probability mass between modes at high noise, where the posterior spans both, while reward-gradient updates do so mainly at noise levels high enough for their prediction to lie between the modes (Sections 5.2 and 5.3).
- In this toy, the choice of $\omega$ and the share of the update at low noise levels set how far the distribution collapses, with much of the drift coming from the repulsion of the worst rollouts, and a bounded $\omega$ (the sign or the positive part) with the weight $1/t^2$ lowers the drift by a factor of 1.4 to 6 without noticeably slowing the reward (Section 5.4, Part I).
- A self-regression toward the old policy acts as a trust region on the gap between the sampler and the trained model, and in this toy it matters less when the rollouts are nearly on-policy but keeps the drift smaller and more consistent across seeds once the sampler lags far behind (Section 5.4, Part II).
- The velocity penalty toward the reference, whose anchor does not follow the model, bounds the total drift from the base model, and with it every penalized run here ends within 0.11 of the best reward reachable at that drift (Section 5.5).
- In this toy the weight of that penalty is better set per method from the KL it produces, since the same weight stops the five methods between 0.25 and 10.3 nats, which for DiffusionNFT, DiffusionOPSD and ReFL follows from how their reward forces scale with the noise level (Appendix F).
- $\beta$ sets the strength of the self-regression toward the old policy relative to the reward term, and with the weights of the derivation it also scales the velocity penalty to $\lambda/\beta$, so the two should be tuned together (Section 5.5).
- With a binary reward the group-advantage methods learn here and the reward-gradient methods do not, and once the reward saturates it no longer keeps the samples on the data, which with the large region they leave unless a reference penalty holds them (Section 5.6).
- In this toy a reward whose maximum lies off the data is hacked unless a reference penalty, calibrated per method, holds the model near the base distribution, and the runs that end above the reward–KL frontier are ones that have left the data (Section 5.6).

These are small CPU runs on 2D data, with one learning rate for all methods and each loss in its theoretical form, so the numbers should be read as qualitative. Image-scale behaviour may differ.

---

## 6. Conclusion

- We write five diffusion RL methods, FlowGRPO, AWM, DiffusionNFT, DiffusionOPSD and ReFL, exactly as one $x$-space gradient with two terms, a reward augmentation and a self-regression.
- The reward augmentation is the contrastive update of the first post with a signed scalar, and the self-regression, which has no counterpart in distillation, pulls the prediction back toward an anchor.
- In this form the five methods differ mainly in four choices, the rewarded point, the base anchor, the signed scalar and the anchor of the self-regression, together with the per-sample weight, and in this toy these choices act on different features of training (Section 5.4).
- A signed advantage can transfer probability mass between modes directly, whereas in this toy a reward gradient does so mainly through its magnitude, which a reward-gradient method therefore benefits from keeping (Section 5.4, Part III).
- DiffusionOPSD is a generalization of ReFL, and in this toy it behaves like ReFL once its normalizations keep the magnitude of the reward gradient.
- A self-regression toward the old policy bounds one iteration and in this toy matters mainly once the sampler lags behind, while a self-regression toward the reference, whose anchor does not move, bounds the whole run.
- The same weight of that reference penalty stops the five methods at very different KL in this toy, and with the derivation's weights it is entangled with $\beta$.
- In this toy, a discrete reward or a reward peaked off the data can remove the signal that kept the samples on the data, and among the terms tested the reference penalty is what then holds them.

---

## Appendix

<details>
<summary>A. Points, posterior means and the stop-gradient identity</summary>

**Velocities and points.** $X[x_t,v_a,r]-X[x_t,v_b,r]=-(t-r)(v_a-v_b)$, so $\|v_a-v_b\|^2=\|X[x_t,v_a,r]-X[x_t,v_b,r]\|^2/(t-r)^2$.

**Posterior means.** On the linear path, the marginal velocity of a distribution is $v=\mathbb E[\epsilon-x_0\mid x_t]$. Taking conditional expectations of $x_t=(1-t)x_0+t\epsilon$ gives $x_t=(1-t)\,\mathbb E[x_0\mid x_t]+t\,\mathbb E[\epsilon\mid x_t]$, and combining the two gives $\mathbb E[x_0\mid x_t]=x_t-t\,v=X[x_t,v,0]$. For the conditional velocity of one pair, $X[x_t,\epsilon-x_0,0]=x_0$.

**The covariance.** If $v_{\text{old}}$ is the marginal velocity of the old policy's rollouts, $\tilde x_{\text{old}}=\mathbb E[\hat x\mid\tilde x_t]$, and for any scalar $\omega$ attached to the rollouts, $\mathbb E[\omega(\hat x-\tilde x_{\text{old}})\mid\tilde x_t]=\mathbb E[\omega\hat x\mid\tilde x_t]-\mathbb E[\omega\mid\tilde x_t]\,\mathbb E[\hat x\mid\tilde x_t]=\operatorname{Cov}(\omega,\hat x\mid\tilde x_t)$.

**The stop-gradient identity.** For any differentiable $B_\theta$ and detached $g$, $\nabla_\theta\|B_\theta-\mathrm{sg}(B_\theta+g)\|^2=2(B_\theta-B_\theta-g)^\top\partial B_\theta/\partial\theta=-2g^\top\partial B_\theta/\partial\theta$. Its value is $\|g\|^2$, which has no gradient.
</details>

<details>
<summary>B. The remaining algebra of the five decompositions</summary>

**From $x$-space back to velocities.** Since $\tilde x_\theta=\tilde x_t-t\,v_\theta(\tilde x_t,t)$, the Jacobian is $J=-t\,\partial v_\theta/\partial\theta$, so every gradient of Section 3 can be read in velocity form. For AWM, $-2(w/t^2)A\,J^\top(\hat x-\tilde x_\theta)=2Aw\,(\partial v_\theta/\partial\theta)^\top(\hat x-\tilde x_\theta)/t$, which is the gradient of $A\,w\,\|v_\theta-v_{\text{cond}}\|^2$ with $v_\theta-v_{\text{cond}}=(\hat x-\tilde x_\theta)/t$.

**FlowGRPO.** On the linear path the score is $\nabla\log p_{t'}(x)=-(x+(1-t')v)/t'$. The reverse-time SDE $dx=[v-\tfrac12\varsigma_{t'}^2\nabla\log p_{t'}]\,dt'+\varsigma_{t'}\,d\bar B$ has the marginals of the ODE for any $\varsigma_{t'}\ge0$, and one Euler-Maruyama step from $t$ to $r=t-\Delta t$ gives

$$
x_r=\Big(1-\frac{\varsigma_t^2\Delta t}{2t}\Big)x_t-\Big(1+\frac{\varsigma_t^2(1-t)}{2t}\Big)\Delta t\,v+\varsigma_t\sqrt{\Delta t}\,\xi ,
$$

that is $\alpha_t=1-\varsigma_t^2\Delta t/2t$, $b_t=(1+\varsigma_t^2(1-t)/2t)\Delta t$ and $\sigma_k=\varsigma_t\sqrt{\Delta t}$, with $\varsigma_t=\varsigma_0\sqrt{t/(1-t)}$ and the denominator taken at the first grid level for $t=1$, as in the FlowGRPO code. The moved point of Section 3 is the drift part, $\tilde x_\theta=\alpha_t x_t-b_t v_\theta(x_t,t)$ (FlowGRPO's $\mu_\theta$), and the transition is $\mathcal N(\tilde x_\theta,\sigma_k^2I)$, which gives the $\log\rho$ of Section 3.

**DiffusionNFT, the two branches.** $X[\tilde x_t,v^\pm,0]=\tilde x_t-t\big((1\mp\beta)v_{\text{old}}\pm\beta v_\theta\big)=(1\mp\beta)\,\tilde x_{\text{old}}\pm\beta\,\tilde x_\theta$, because $X$ is affine in $v$. The weights $\hat r$ and $1-\hat r$ add up to one, which is why the self-regression weight $\beta^2/t^2$ does not depend on the advantage.

**DiffusionNFT, the factor of $\beta$ in the code.** The weights of Section 3 are the gradient of $\mathcal L_{\text{NFT}}$ as written. The official DiffusionNFT code divides both branches of its loss by $\beta$ (`r * positive_loss / beta + (1 - r) * negative_loss / beta`), which gives $W=\beta/t^2$ with the same $\omega$. It also multiplies the loss by its advantage clip $A_{\max}$, which undoes $\hat r=\tfrac12+\mathrm{clip}(A,-A_{\max},A_{\max})/2A_{\max}$; our toy has $A_{\max}=1$. The direction is the same, but the two terms scale differently with $\beta$. In the code the reward term $W\omega=\mathrm{clip}(A,-1,1)/t^2$ no longer depends on $\beta$, and only the self-regression $\beta/t^2$ does. Under Adam an overall factor changes nothing, but it does change the balance between this loss and any other term, such as a velocity penalty. We implement the derivation; Section 5.5 shows when the factor matters, and the paragraph below works it out.

**$\beta$, the self-regression and the penalty, term by term.** Write $\bar A=\mathrm{clip}(A,-1,1)$, $d_{\text{rwd}}=\hat x-\tilde x_{\text{old}}$, $d_{\text{old}}=\tilde x_\theta-\tilde x_{\text{old}}$ and $d_{\text{ref}}=\tilde x_\theta-\tilde x_{\text{ref}}$. In the bracket of the boxed gradient of Section 2, $\nabla_\theta\mathcal L=-2J^\top[\,\cdot\,]$, DiffusionNFT with a velocity penalty reads

$$
\text{derivation:}\quad\frac1{t^2}\Big[\beta\bar A\,d_{\text{rwd}}-\beta^2\,d_{\text{old}}-\lambda\,d_{\text{ref}}\Big],
\qquad
\text{code:}\quad\frac1{t^2}\Big[\bar A\,d_{\text{rwd}}-\beta\,d_{\text{old}}-\lambda_{\text{code}}\,d_{\text{ref}}\Big],
$$

the second being the first divided by $\beta$, as the code divides its loss. Each curve of the $\beta$ figure of Section 5.5 is one reading of these two brackets.

- **DiffusionNFT without a penalty, flat (panel a).** Only the first two terms are there, and their ratio is $\beta\,d_{\text{old}}/(\bar A\,d_{\text{rwd}})$. The self-regression is the term with $\beta$, but its anchor is the old policy, which the model stays close to in this regime, so $d_{\text{old}}$ is small whatever weight it is given. What remains is an overall factor $\beta$, which Adam divides out. The small residual differences are likely due to gradient clipping instead: at $\beta=0.1$ the gradient norm (median 0.07) never reaches the clip of 1, at $\beta=1$ 41% of the steps are clipped and at $\beta=2$ 81%.
- **DiffusionOPSD with raw steps and a fixed normalizer, flat as well (panel a).** Against a reward force $\beta\nabla R$ its self-regression has the weight $\beta^2/(\eta\kappa)$ (see the length of the force below), which balances at $(\eta\kappa/\beta)\|\nabla R\|$ from the old prediction. With the step budget $\eta\kappa=0.1$ of this post that bound is $\|\nabla R\|$ at $\beta=0.1$ and $0.05\|\nabla R\|$ at $\beta=2$, about 0.03 to 0.06 on the slopes of the reward, while a prediction moves 0.003 to 0.004 from $\tilde x_{\text{old}}$ in one iteration on average and at most about 0.01. Even the shortest bound is therefore rarely reached, and the curve stays flat.
- **DiffusionOPSD with normalized steps and the adaptive normalizer, nearly flat (panel a).** Both normalizations divide the length of $\nabla R$ out of the reward force (Section 3), leaving it about $\beta/c$ long. The curve lies 0.08 to 0.10 below the one with raw steps, a gap that belongs to Part III and not to $\beta$, and falls only slightly with $\beta$, from 0.903 to 0.879.
- **The two penalty curves (panels b, c, d).** The third term is the only one that does not carry $\beta$, so the ratio of the penalty to the reward term is $\lambda/(\beta\bar A)$ under the derivation and $\lambda_{\text{code}}/\bar A$ under the code. Lowering $\beta$ under the derivation therefore strengthens the penalty: at $\beta=0.1$ a weight of 0.1 acts as 1, and the run ends where the sweep of Section 5.5 ends at that weight (reward 0.450 against 0.451, KL 0.34 for both). Plotted against $\lambda/\beta$, the five derivation runs and the five code runs fall on that one sweep (panel d). DiffusionOPSD's weights carry the same $\beta^2$, so at its $\beta=0.1$ its penalty too is ten times the nominal weight, which, together with its shorter reward force (Appendix F), would explain why it stops earliest in Section 5.5.

**DiffusionNFT, the adaptive weights of the code.** The code also replaces the weight $1/t^2$ of each branch by $1/\gamma_\pm$, with $\gamma_\pm$ the detached mean of $|\tilde x^\pm-\hat x|$ over the coordinates. With $a_+=\hat r/\gamma_+$ and $a_-=(1-\hat r)/\gamma_-$, the gradient of $a_+\|\tilde x^+-\hat x\|^2+a_-\|\tilde x^--\hat x\|^2$ is $2\beta J^\top[a_+(\tilde x^+-\hat x)-a_-(\tilde x^--\hat x)]$, the boxed form with $W_{\text{rwd}}=W_{\text{reg}}=\beta^2(a_++a_-)$ and $\omega=(a_+-a_-)/(\beta(a_++a_-))$, as for DiffusionOPSD. At $\theta=\theta_{\text{old}}$, $\tilde x^\pm=\tilde x_{\text{old}}$, so $\gamma_+=\gamma_-=\gamma$, the mean of $|\tilde x_{\text{old}}-\hat x|$, and $\omega=(2\hat r-1)/\beta=\mathrm{clip}(A,-1,1)/\beta$ with $W=\beta^2/\gamma$. The reward force is then $\beta\,\mathrm{clip}(A,-1,1)\,(\hat x-\tilde x_{\text{old}})/\gamma$, whose length depends neither on how far the rollout lies from the old prediction nor on $t$. For AWM the same normalizer, $\gamma$ the mean of $|\tilde x_\theta-\hat x|$, turns $A\,\|\tilde x_\theta-\hat x\|^2/\gamma$ into the boxed form with $W_{\text{rwd}}=1/\gamma$, and the reward force $A(\hat x-\tilde x_\theta)/\gamma$.

**DiffusionOPSD, the length of the force.** Because $\Delta_-\approx-\Delta_+$ when the gradient direction varies little over the trust radius, both reward terms point along $+\nabla R$, and $F_{\text{rwd}}=\beta(a_+\Delta_+-a_-\Delta_-)\approx(\beta/\gamma)\,\Delta_+$ when $\gamma_+\approx\gamma_-=\gamma$. With normalized steps and adaptive normalizers, $\Delta_+=\eta\kappa\,\nabla R/\|\nabla R\|$ and $\gamma=c\,\eta\kappa$, with $c$ the mean absolute component of $\nabla R/\|\nabla R\|$, between $1/2$ and $1/\sqrt2$ in two dimensions, so $F_{\text{rwd}}\approx(\beta/c)\,\nabla R/\|\nabla R\|$. With raw steps, which apply the step budget to $\nabla R$ itself, $\Delta_+\approx\eta\kappa\nabla R$ to first order. With a fixed normalizer $\gamma=\eta\kappa$, this gives $F_{\text{rwd}}\approx\beta\,\nabla R$ and $W_{\text{reg}}=\beta^2/(\eta\kappa)$, so the per-iteration fixed point lies $(\eta\kappa/\beta)\nabla R$ from $\tilde x_{\text{old}}$.

**DiffusionNFT under the velocity penalty.** With the penalty $\lambda\|v_\theta-v_{\text{ref}}\|^2$, the per-sample force is $\frac{\beta^2}{t^2}\big[-(\tilde x_\theta-\tilde x_{\text{old}})+\omega(\hat x-\tilde x_{\text{old}})\big]-\frac{\lambda}{t^2}(\tilde x_\theta-\tilde x_{\text{ref}})$. If the old policy has caught up with the policy, $\tilde x_{\text{old}}=\tilde x_\theta$, and the average over the rollouts behind one noisy state vanishes when $\lambda(\tilde x_\theta-\tilde x_{\text{ref}})=\beta^2\,\mathbb E[\omega(\hat x-\tilde x_\theta)\mid\tilde x_t]$. With $\omega=\mathrm{clip}(A,-1,1)/\beta$, this is the balance distance $\beta\,\|\operatorname{Cov}(\mathrm{clip}(A,-1,1),\hat x\mid\tilde x_t)\|/\lambda$ of Section 5.5. With the code's weight $\beta/t^2$ the balance reads $\lambda(\tilde x_\theta-\tilde x_{\text{ref}})=\beta\,\mathbb E[\omega(\hat x-\tilde x_\theta)\mid\tilde x_t]$, and the distance $\|\operatorname{Cov}(\mathrm{clip}(A,-1,1),\hat x\mid\tilde x_t)\|/\lambda$ no longer depends on $\beta$. For ReFL the same balance reads $\frac{\lambda}{t^2}(\tilde x_\theta-\tilde x_{\text{ref}})=\tfrac12\nabla R$.

**Velocity penalty.** $\lambda\|v_\theta-v_{\text{ref}}\|^2=(\lambda/t^2)\|\tilde x_\theta-\tilde x_{\text{ref}}\|^2$ by Appendix A, a self-regression with $W_{\text{reg}}=\lambda/t^2$.

**Moving and fixed base anchors.** $\omega(\tilde x_{\text{rwd}}-\mathrm{sg}(\tilde x_\theta))=\omega(\tilde x_{\text{rwd}}-\tilde x_{\text{old}})-\omega(\mathrm{sg}(\tilde x_\theta)-\tilde x_{\text{old}})$, and the last term contributes to the gradient exactly as a self-regression toward $\tilde x_{\text{old}}$ with weight $W_{\text{rwd}}\,\omega$, since both are evaluated at the current value of $\tilde x_\theta$.
</details>

<details>
<summary>C. Fixed points of one outer iteration</summary>

If the network could move one prediction freely, gradient descent on the boxed gradient would stop where the bracket vanishes.

- DiffusionNFT and DiffusionOPSD: $\tilde x_\theta=\tilde x_{\text{old}}+g$, with $g=\omega(\hat x-\tilde x_{\text{old}})$, respectively $g=\omega_1\Delta_++\omega_2\Delta_-\approx\Delta_+/\beta$.
- AWM with a penalty $\lambda/t^2$ toward the old policy: $\lambda(\tilde x_\theta-\tilde x_{\text{old}})=wA(\hat x-\tilde x_\theta)$, so $\tilde x_\theta=(\lambda\tilde x_{\text{old}}+wA\hat x)/(\lambda+wA)$, which attracts for $wA>-\lambda$. Without the penalty the fixed point is $\hat x$ for $A>0$. For $A<0$ the bracket again vanishes only at $\hat x$, but there the loss has a maximum and no minimum exists.
- FlowGRPO: the gradient is switched off when $\rho$ leaves $[1-\varepsilon_{\text{clip}},1+\varepsilon_{\text{clip}}]$, which bounds $\|x_r-\tilde x_\theta\|^2$ to within $2\sigma_k^2\log(1\pm\varepsilon_{\text{clip}})$ of $\|x_r-\tilde x_{\text{old}}\|^2$.
- ReFL: $\nabla R(\tilde x_\theta)=0$, a critical point of the reward.
</details>

<details>
<summary>D. Gradient check</summary>

In float64, on one batch of 128 rollouts with the policy perturbed away from the old policy, we compared the gradient of each method's own loss with that of its decoupled form.

| loss | relative difference of the gradients |
|---|---|
| FlowGRPO (clip radius 0.02, 7% of the batch clipped) | $1.5\times10^{-16}$ |
| AWM | $8.1\times10^{-16}$ |
| AWM with the adaptive weight | $5.7\times10^{-16}$ |
| DiffusionNFT | $1.7\times10^{-15}$ |
| DiffusionNFT with the code's weight $\beta/t^2$ ($\beta=0.1$; the loss divided by $\beta$) | $8.1\times10^{-16}$ |
| DiffusionNFT with the adaptive weights of the code | $6.1\times10^{-16}$ |
| DiffusionOPSD | $2.5\times10^{-16}$ |
| ReFL | $1.7\times10^{-16}$ |
| velocity penalty | $5.7\times10^{-14}$ |

{#tbl:gradcheck} Relative difference between the gradient of each method's own loss and that of its decoupled form.

ReFL against its DiffusionOPSD proxy at $\theta=\theta_{\text{old}}$, on the same rollouts, noise levels and noises:

| proxy | smallest per-sample cosine of the reward forces | spread of the ratio of force lengths (max / min) | cosine of the parameter gradients |
|---|---|---|---|
| normalized steps, adaptive normalizer ($\kappa=0.1$, $\eta=1$) | 1.000000 | 435 | 0.833 |
| raw steps, fixed normalizer ($\kappa=0.2$, $\eta=0.5$) | 1.000000 | 1.000 | 1.000000 |

{#tbl:proxy} ReFL against its two DiffusionOPSD proxies.

</details>

<details>
<summary>E. Toy details</summary>

- **Base model.** 4×256 SiLU MLP with the 33-dimensional time embedding of the first post, trained by flow matching for 20k steps (batch 1024, AdamW, learning rate $2\times10^{-3}$ with cosine decay, EMA 0.9995).
- **Reward.** Heights 1 and 0.5, width $\sigma_R=0.5$ in standardized coordinates (0.35 in the raw two-moons coordinates), peaks at the raw points (0, 1) and (1, -0.5); the off-manifold variant moves the high peak to (0, 1.3). The discrete rewards are $R=\mathbf 1[\|x-x_c\|<r_{\text{disk}}]$ with $x_c$ the standardized raw point (0, 1) and $r_{\text{disk}}=0.5$ or $0.25$ in standardized coordinates.
- **RL.** 300 outer iterations of 512 rollouts in 32 groups of 16. Advantage: group mean, batch standard deviation plus $10^{-4}$, clipped at $\pm5$. Four Adam steps per iteration (learning rate $3\times10^{-5}$, gradient clipping at 1), each with a fresh noise level and noise per rollout. Old policy: $\theta_{\text{old}}\leftarrow\nu_i\theta_{\text{old}}+(1-\nu_i)\theta$ with $\nu_i=\min(0.005\,i,0.5)$.
- **Methods.** FlowGRPO: SDE noise level $\varsigma_0=0.7$, clip radius $\varepsilon_{\text{clip}}=0.2$, exact Gaussian ratio (two dimensions), one stored transition per rollout and step, drawn uniformly. AWM: $w(t)=1$, $t$ uniform in $[0.02,0.98]$. DiffusionNFT: $\beta=1$, theoretical weights $\beta^2/t^2$ as derived (Section 5.4 also runs the code's $\beta/t^2$, the loss divided by $\beta$), $t$ uniform in $[0.02,0.98]$. DiffusionOPSD: $M=2$ raw steps $h\nabla R$ with $h=\eta\kappa/M$, the fixed normalizer $\gamma_\pm=\eta\kappa$, trust radius $\kappa=0.2$ (absolute, since the data have unit radius) and $\eta=0.5$, so a step budget $\eta\kappa=0.1$; $\beta=0.1$, $t$ uniform in $[0.02,0.98]$; Section 5.4 changes these settings one at a time. ReFL: the loss $-R(\tilde x_\theta)$ with unit weight, $t$ uniform in $[0.02,0.98]$.

The range of $t$ each method draws from, which sits outside the decomposition and is a setting of its own:

All four renoising methods draw $t$ uniformly from $[0.02,0.98]$, so no comparison in this post rests on the range; FlowGRPO instead reuses the levels of its own sampler grid. Narrowing the range is an ablation of its own:

| upper end of the range | DiffusionOPSD: reward / mass | ReFL: reward / mass |
|---|---|---|
| 0.98 (used here) | 0.980 / 0.991 | 0.981 / 0.992 |
| 0.8 | 0.989 / 0.994 | 0.992 / 0.997 |
| 0.5 | 0.941 / 0.896 | 0.965 / 0.941 |

{#tbl:t-range} Final reward and mass on the high moon after 300 iterations, mean over three seeds; the drift stays between 4.2 and 4.8 nats throughout (16-step samples). Of the three ranges, both methods do best when the range stops a little short of pure noise, plausibly because near pure noise the prediction is nearly the global posterior mean and its reward gradient says little about where a particular sample should go, and both lose mass on the high moon when the range is cut to 0.5, presumably because each prediction then stays near one moon and the gradient sees the other bump only along the boundary between them. With the off-manifold reward of Section 5.6 the same narrowing doubles or more than doubles how far both leave the data, from an off-manifold fraction of 0.37 to 0.72 for DiffusionOPSD and from 0.32 to 0.84 for ReFL, presumably because low noise levels let a reward-gradient method climb to the nearest peak sample by sample.
- **Velocity penalty.** $\lambda\|v_\theta(\tilde x_t,t)-v_{\text{ref}}(\tilde x_t,t)\|^2$ at the noisy state on which each method's loss is evaluated ($\tilde x_t$, or the stored state $x_t$ for FlowGRPO), with the base model as the reference; the sweeps of Sections 5.5 and 5.6 use $\lambda\in\{0,0.001,0.003,0.01,0.03,0.1,0.3,1,3\}$, three seeds each, for both rewards; Appendix F repeats the ReFL sweep with $t\in[0.02,0.5]$. The matched weights of Section 5.6 (0.05, 0.92, 0.7, 0.03 and 0.2 for FlowGRPO, AWM, DiffusionNFT, DiffusionOPSD and ReFL) are the ones, among the weights tried with the two-moons reward, whose final KL is closest to 1 nat.
- **Evaluation.** ODE samples from fixed noises, 2000 during training and 4000 at the end; kNN estimators with $k=5$.

Final metrics with 8-step rollouts and samples:

| method | reward | mass on the high moon | KL<br>(model ‖ base) | KL<br>(base ‖ model) | off-manifold |
|---|---|---|---|---|---|
| FlowGRPO | 0.980 | 1.000 | 27.0 | 7.91 | 0.000 |
| AWM | 0.992 | 1.000 | 36.5 | 7.41 | 0.001 |
| DiffusionNFT | 0.938 | 0.999 | 32.5 | 7.00 | 0.216 |
| DiffusionOPSD | 0.987 | 0.994 | 10.5 | 5.38 | 0.003 |
| ReFL | 0.988 | 0.994 | 10.5 | 5.52 | 0.003 |

{#tbl:k8} One of the three DiffusionNFT seeds is still in its off-manifold excursion after 300 iterations, hence the 0.216.

Self-regression ablations at the end of training (16 steps): DiffusionNFT without self-regression reaches a reward of 0.992 and a KL of 11.3 (default 0.976 and 10.0); AWM with a self-regression toward $\tilde x_{\text{old}}$ (weight $1/t^2$) reaches 0.982 and 23.9 (default 0.992 and 29.3). Standard deviations over seeds of the main table: reward at most 0.003, mass at most 0.0001, KL(model ‖ base) 0.02 to 4.2 (the collapsed FlowGRPO runs are the noisiest).
</details>

<details>
<summary>F. Where the velocity penalty binds</summary>

In $x$-space the penalty is a self-regression toward the reference prediction with weight $\lambda/t^2$. A prediction comes to rest where the reward force balances it, at a distance $\ell(t)$ from the reference prediction that shrinks as $1/\lambda$.

- DiffusionNFT's reward force carries the same factor $1/t^2$. The factor cancels, and over iterations $\ell=\beta\,\|\operatorname{Cov}(\mathrm{clip}(A,-1,1),\hat x\mid\tilde x_t)\|/\lambda$, the covariance of Section 2. It is large at high noise, where the posterior spans both moons, and small near the data.
- ReFL's reward force $\tfrac12\nabla R$ has no $1/t^2$, so $\ell=t^2\|\nabla R\|/(2\lambda)$, which grows with the noise level and is shortest near the data.

![The distance from the reference prediction at which the penalty (lambda = 1) balances the reward force, at the start of training, against the noise level t. For each method the line is the median over regions of the plane and the shaded band the 25-75% range over them. Both methods draw t from [0.02, 0.98] in training.](materials/kl_t.png)

Over the range both methods draw from, ReFL's balance distance is the shorter of the two at every level, and the factor closes as the noise grows: 0.01390 against 0.1093 at $t=0.3$, 0.05047 against 0.2137 at $t=0.5$ and 0.1092 against 0.1822 at $t=0.8$, a factor of 7.9, 4.2 and 1.7. The same $\lambda$ therefore stops ReFL earlier, by less the wider the range it draws from. The weight that halves the gain over the base model is about 0.7 for DiffusionNFT and 0.2 for ReFL, a factor of about three. Repeating the sweep with ReFL drawing $t$ only from $[0.02,0.5]$ moves its halving point to 0.11 and so doubles the factor, because the levels it then draws from are the ones where its balance distance is shortest (0.623 against 0.792 in reward at $\lambda=0.1$, and 0.372 against 0.529 at $\lambda=0.3$). For DiffusionNFT the penalty acts first near the data, where the covariance is small. There it would hold fixed the part of the model that keeps samples sharp and on the moons, which we take to be the part whose lag causes the off-manifold excursion (Section 5.4, Part I). The high-noise part, which sets which moon a sample goes to, would stay free until $\lambda$ reaches the size of the covariance, which is consistent with where the reward drops (@tbl:kl-sweep). DiffusionOPSD's reward force, about $\beta\nabla R$ with its settings (Appendix B), has no factor $1/t^2$ either, and at $\beta=0.1$ it is shorter than ReFL's $\tfrac12\nabla R$. The same weight therefore stops it before ReFL, and in the experiments it stops earliest of the five (right panel of @fig:pareto).

</details>

---

## Code

All experiments of this post can be rerun from [`demo/`](demo/). The notebook [`demo/diffusion_rl.ipynb`](demo/diffusion_rl.ipynb) trains the base model and every RL run, prints every table and writes every figure and animation to [`materials/`](materials/). The functions it calls are in [`demo/rl.py`](demo/rl.py). Everything runs on CPU: the base model takes about 2 minutes, the main comparison about 3 minutes, and the ablations, the off-manifold reward, the penalty sweep and the discrete reward (600 runs) about 55 minutes, with 15 runs side by side (`pip install -r demo/requirements.txt`, then run the notebook from top to bottom).

| Post | Notebook | Where to look in `rl.py` |
|---|---|---|
| The title video | part 0 | `Dist1D`, `anim_intro` |
| Section 2, the decoupled loss | part 0 | `Points`, `self_regression`, `reward_augmentation`, `decoupled_loss`, `forces` |
| Section 3, the five methods | part 0 | `FlowGRPO`, `AWM`, `DiffusionNFT`, `DiffusionOPSD`, `ReFL`, `ReFLProxy`; each has `anchors`, `weights` and `original_loss` |
| Appendix D, gradient check | part 0 | `gradient_check` |
| Section 5.1, base model, reward, tilted targets | part 1 | `train_base`, `Reward`, `tilted`, `prepare_refs`, `evaluate_base`, `fig_reward` |
| Section 5.2, the forces | part 2 | `update_field`, `inner_loop`, `forces_figures` |
| Section 5.3, training behaviour of the five methods | part 3 | `RLTrainer.step`, `train_rl`, `main_jobs`, `OPSD_SETTINGS`, `MAIN_SHOW`, `main_figures` |
| Section 5.4, one ingredient at a time | part 4 | `ABLATIONS` (including `ABLATIONS["stale"]`, the lagging old policy, through the option `n_inner`), `ablation_jobs`, `fig_ablation`; for DiffusionOPSD the `RLCfg` fields `opsd_step`, `opsd_gamma`, `t_small` and `fig_opsd_grad` |
| Section 5.5, the velocity penalty | part 4 | `fig_pareto`, `kl_budget_table`, `ABLATIONS["kl"]`, `ABLATIONS["klsweep"]`, `fig_kl_sweep`, `fig_kl_curves`, `fig_kl_t`; for $\beta$ the option `nft_weight` (derivation or code), `ABLATIONS["beta"]`, `ABLATIONS["nftweight"]` and `fig_beta` |
| Section 5.6, a discrete reward | part 5 | `REWARD_REGIONS`, `DISCRETE`, `discrete_jobs`, `bernoulli_kl`, `fig_discrete_curves` |
| Section 5.6, a reward that can be hacked | part 4 | `HACK`, `HACK_TERMS`, `MATCHED_LAMBDA` (calibrated with `ABLATIONS["klmatch"]`), `HACK_SWEEP`, `hack_jobs`, `hack_figures`, `fig_kl_sweep` |
| The interactive page | part 6 | `export_live` (and `live/core.js`, `live/app.js`) |

{#tbl:code} Where each part of the post is in the notebook and in `demo/rl.py`.

A single run can also be started from the command line, for example `python demo/rl.py train --method nft --seed 0 --group main_k16`, after training the base model with `python demo/rl.py base`. One outer iteration (rollout, advantage, noise level and noise, anchors, weights, loss, refresh of the old policy) is spelled out in `RLTrainer.step`, and every method overrides only the hooks in which it differs.

The interactive page lives in `live/`: `index.html` and `app.js` are the interface, `core.js` holds the five original losses and their decoupled forms in JavaScript, and `data.js` (the base network, rollouts and recorded runs) is written by `export_live` in `rl.py`. `node live/test_core.mjs` checks `core.js` against PyTorch.

---

## Citation

This post expands Examples 1 to 4, 8 and 9 of the [FewStepRL paper](https://arxiv.org/abs/2611.08240). If you find it helpful, please cite

```bibtex
@article{lin2026fewsteprl,
  title   = {FewStepRL: Fine-tuning Few-step Diffusion Models with Reinforcement Learning},
  author  = {Lin, Haitao and Ren, Minsi and Li, Yang and Ge, Xingtong and
             Hu, Zheyuan and Hu, Peiyan and Wu, Tailin},
  journal = {arXiv preprint arXiv:2611.08240},
  year    = {2026}
}
```
