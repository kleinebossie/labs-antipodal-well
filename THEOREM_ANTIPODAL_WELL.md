# Formal Analysis: The Antipodal Square-Well Mechanism in Appended Shifted Legendre and Modified Jacobi Sequences

> **Verification Script:** Every exact identity (Lemma 1, Theorem 1), exact disjoint antipodal pairing count and 6-prime both-class residual continuity check (Theorem 2 & Proposition 1 at $p = 2{,}017;\; 5{,}003;\; 5{,}009;\; 10{,}009;\; 20{,}011;\; 20{,}021$), mesoscopic edge-jump check across symmetric and asymmetric $(t, f)$ pairs up to $p = 200{,}009$ ($L = 211{,}575$), Unified Empirical Law 1 (Legendre + Modified Jacobi up to $L = 210{,}409$), and large-$L$ pure-`int64` direct-sum cross-check ($p = 50{,}021$) is verified by running:
> ```bash
> # Linux / macOS
> .venv/bin/python verify_theorem.py
>
> # Windows (PowerShell)
> .venv\Scripts\python.exe verify_theorem.py
> ```

---

## 1. Setup and Notation

Let $p$ be an odd prime, let $\left(\frac{n}{p}\right) \in \{-1, 0, +1\}$ denote the standard multiplicative Legendre symbol, and define the modified Legendre sequence map $\chi_p : \mathbb{Z}/p\mathbb{Z} \to \{-1, +1\}$ by $\chi_p(n) = \left(\frac{n}{p}\right)$ for $n \not\equiv 0 \pmod p$ and $\chi_p(0) = \sigma_0 \in \{-1, +1\}$. Given fractional parameters $f \in (0, \tfrac{1}{2})$ and $t \in (0, \tfrac{1}{2} - f)$, define integer shift $r = \lfloor f p \rfloor$ and sequence length $L = \lfloor (1 + t) p \rfloor$, assuming $p$ is large enough that $r \ge 1$ and $L > p$. The **appended shifted Legendre sequence** $S = (s_0, s_1, \dots, s_{L-1}) \in \{-1, +1\}^L$ is:
$$s_i = \chi_p(r + i \bmod p), \qquad 0 \le i \le L - 1.$$
*(Remark on parameter range: $0 < t < \tfrac{1}{2} - f$ already guarantees both that the Antipodal Overlap Window $I_{\mathrm{anti}}$ lies strictly inside the non-wrapped interior $[L - p,\; p - 1]$ — since $2p - L - 2r + 1 - (L - p) = 3p - 2L - 2r + 1 \ge (1 - 2t - 2f)p + 1 > 0$ — and that $r + L - 1 < \tfrac{3}{2}p < 2p$, so $r + i \equiv 0 \pmod p$ occurs at the unique index $i_0 = p - r > p - 2r$ strictly outside $I_{\mathrm{anti}}$.)*

For convenience, set $s_m = 0$ for all $m \notin \{0, 1, \dots, L - 1\}$. The aperiodic autocorrelations, sidelobe energy, and Golay merit factor are:
$$C_k = \sum_{j=0}^{L-1-k} s_j s_{j+k} \quad (1 \le k \le L - 1), \qquad E(S) = \sum_{k=1}^{L-1} C_k^2, \qquad F(S) = \frac{L^2}{2 E(S)}.$$

Let $\Delta E(i) = E(S^{(i)}) - E(S)$ denote the exact integer energy change caused by flipping the single bit $s_i \mapsto -s_i$.

---

## 2. Lemma 1 (Exact Single-Bit Flip Energy Formula — Unconditional)

**Lemma 1.** *For any binary sequence $S \in \{-1, +1\}^L$ and any index $0 \le i \le L - 1$,*
$$\Delta E(i) = 4(L - 1) + 8 A_i - 4 s_i W_i,$$
*where*
$$A_i = \sum_{k=1}^{\min(i, L-1-i)} s_{i-k} s_{i+k}, \qquad W_i = \sum_{k=1}^{L-1} C_k (s_{i-k} + s_{i+k}).$$

**Proof.** Flipping $s_i \mapsto -s_i$ changes the $k$-th aperiodic autocorrelation by $\delta C_k = -2 s_i (s_{i-k} + s_{i+k})$. Therefore:
$$\Delta E(i) = \sum_{k=1}^{L-1} \bigl(2 C_k \delta C_k + (\delta C_k)^2\bigr) = -4 s_i \sum_{k=1}^{L-1} C_k (s_{i-k} + s_{i+k}) + 4 \sum_{k=1}^{L-1} \bigl(s_{i-k}^2 + s_{i+k}^2 + 2 s_{i-k} s_{i+k}\bigr).$$
Since $s_{i-k}^2 = 1$ for $1 \le k \le i$ (and $0$ otherwise) while $s_{i+k}^2 = 1$ for $1 \le k \le L - 1 - i$ (and $0$ otherwise), we have $\sum_{k=1}^{L-1} (s_{i-k}^2 + s_{i+k}^2) = i + (L - 1 - i) = L - 1$. Similarly, $s_{i-k} s_{i+k}$ is nonzero precisely for $1 \le k \le \min(i, L - 1 - i)$, yielding $8 A_i$. $\square$

---

## 3. Theorem 1 (Exact Global Mean Barrier Identity — Unconditional)

**Theorem 1.** *For every binary sequence $S \in \{-1, +1\}^L$ with $L \ge 2$,*
$$\frac{1}{L} \sum_{i=0}^{L-1} \frac{\Delta E(i)}{4L} = \frac{L - 1}{L} - \frac{1}{F(S)} + \frac{2}{L^2} \sum_{m=1}^{\lfloor (L-1)/2 \rfloor} C_{2m},$$
*and the final remainder satisfies the unconditional bound*
$$\left|\frac{2}{L^2} \sum_{m=1}^{\lfloor (L-1)/2 \rfloor} C_{2m}\right| \le \frac{1}{\sqrt{L \cdot F(S)}}.$$
*In particular, for any family of appended shifted Legendre sequences converging to the Borwein–Choi–Jedwab limit $F_{\mathrm{BCJ}} = 6.3420617198\dots$ (largest real root of $29x^3 - 249x^2 + 417x - 27 = 0$; Borwein, Choi & Jedwab, 2004, Section 3; Jedwab, Katz & Schmidt, 2013, Theorem 1.1),*
$$\lim_{p \to \infty} \frac{1}{L} \sum_{i=0}^{L-1} \frac{\Delta E(i)}{4L} = 1 - \frac{1}{F_{\mathrm{BCJ}}} = 0.84232257\dots \approx 0.842323.$$

**Proof.** Summing $s_i W_i$ over all $0 \le i \le L - 1$ gives:
$$\sum_{i=0}^{L-1} s_i W_i = \sum_{k=1}^{L-1} C_k \left(\sum_{i=k}^{L-1} s_i s_{i-k} + \sum_{i=0}^{L-1-k} s_i s_{i+k}\right) = \sum_{k=1}^{L-1} C_k (C_k + C_k) = 2 E(S).$$
Likewise, every pair $(a, b)$ with $0 \le a < b \le L - 1$ and $b - a = 2m$ even appears exactly once in $A_{(a+b)/2}$, so $\sum_{i=0}^{L-1} A_i = \sum_{m=1}^{\lfloor(L-1)/2\rfloor} C_{2m}$. Dividing Lemma 1 by $4 L^2$ and substituting $2 E(S) / L^2 = 1 / F(S)$ yields the exact identity. Applying the Cauchy–Schwarz inequality gives:
$$\left|\frac{2}{L^2} \sum_{m=1}^{\lfloor (L-1)/2 \rfloor} C_{2m}\right| \le \frac{2}{L^2} \sqrt{\frac{L}{2} \sum_{m=1}^{\lfloor(L-1)/2\rfloor} C_{2m}^2} \le \frac{2}{L^2} \sqrt{\frac{L}{2} E(S)} = \frac{1}{\sqrt{L \cdot F(S)}} = O(L^{-1/2}),$$
completing the proof. $\square$

---

## 4. Theorem 2 (Exact Global 3-Level Disjoint Antipodal Pairing Step Function — Unconditional)

Define the **Antipodal Overlap Window** $I_{\mathrm{anti}}$ as the set of indices whose residue $r + i \pmod p$ is the additive negation of a residue in the wrapped boundary overlap segment $[r,\; r + L - 1 - p]$:
$$I_{\mathrm{anti}} = \bigl[\, 2p - L - 2r + 1, \; p - 2r \,\bigr], \qquad |I_{\mathrm{anti}}| = L - p.$$
Under $0 < t < \tfrac{1}{2} - f$ (with $r = \lfloor f p \rfloor \ge 1$ and $L = \lfloor (1+t)p \rfloor > p$), $I_{\mathrm{anti}}$ lies strictly inside the non-wrapped interior $[L - p,\; p - 1]$.

**Theorem 2 (Exact Disjoint Antipodal Pairing Step Function).** *Assume $f \in (0, \tfrac{1}{2})$ and $0 < t < \tfrac{1}{2} - f$ with $r = \lfloor f p \rfloor \ge 1$ and $L = \lfloor (1 + t) p \rfloor > p$. For any index $i \in [0, L - 1]$ away from the unique zero-residue index $i_0 = p - r$, expand $s_i W_i$ as the exact 4-point sum:*
$$s_i W_i = \underbrace{\sum_{k=1}^{i} \sum_{j=0}^{L-1-k} s_i s_{i-k} s_j s_{j+k}}_{T_L(i)} \;+\; \underbrace{\sum_{k=1}^{L-1-i} \sum_{j=0}^{L-1-k} s_i s_{i+k} s_j s_{j+k}}_{T_R(i)}.$$
*Partition the pairs $(k, j)$ in $T_L(i)$ and $T_R(i)$ into three **strictly disjoint** sets:*
1. ***Identity pairings $\mathcal{P}_{\mathrm{id}}(i)$:*** *$j = i - k$ in $T_L(i)$; $j = i$ in $T_R(i)$. Their exact sum is $\mathcal{I}(i) = L - 1$.*
2. ***Disjoint antipodal pairings $\mathcal{P}_{\mathrm{anti}}(i)$:*** *$r + j \equiv -(r + i) \pmod p$ with $j \ne i - k$ in $T_L(i)$; $r + j + k \equiv -(r + i) \pmod p$ with $j \ne i$ in $T_R(i)$. Let $\mathcal{A}(i)$ denote their sum.*
3. ***Non-paired residual terms $\mathcal{P}_{\mathrm{res}}(i)$:*** *all remaining pairs $(k, j)$, with sum $\mathcal{R}(i)$.*

*Then, with $j_1 = p - 2r - i$ and $j_2 = 2p - 2r - i = j_1 + p$:*
1. *(Exact coherent sign, independent of $p \bmod 4$): Every pair in $\mathcal{P}_{\mathrm{anti}}(i)$ whose four indices avoid the single zero residue $0 \pmod p$ contributes exactly $+1$:*
   $$s_i s_{i-k} s_{j^*} s_{j^*+k} = \chi_p(r+i)\chi_p(r+i-k)\chi_p(-(r+i))\chi_p(-(r+i-k)) = \chi_p(-1)^2 = +1.$$
2. *(Exact global 3-level step function in $\mathcal{A}(i)$): Accounting explicitly for the excluded identity-overlap lag ($k = |i - j^*|$ per active $j^* \in \{j_1, j_2\} \cap [0, L-1]$) and the single possible lag touching $0 \pmod p$ (which yields $\varepsilon_i = 0$ identically when $p \equiv 1 \pmod 4$, and $\varepsilon_i \in \{0, -2\}$ when $p \equiv 3 \pmod 4$), for every index $i \in [0, L - 1] \setminus \{i_0\}$ (with $i_0 = p - r$):*
   - ***Left exterior*** ($0 \le i \le 2p - L - 2r$): *only $j_1 \in [L - p,\; p - 2r] \subset [0, L - 1]$ is in-bounds, with $i + j_1 = p - 2r < L - 1$, giving:*
     $$\mathcal{A}(i) = (p - 2r - 1) + \varepsilon_i, \qquad \varepsilon_i \in \{0, -2\}.$$
   - ***Inside $I_{\mathrm{anti}}$*** ($2p - L - 2r + 1 \le i \le p - 2r$): *both $j_1 \in [0, L - p - 1]$ and $j_2 \in [p, L - 1]$ lie in $[0, L - 1]$, giving:*
     $$\mathcal{A}(i) = (2L - p - 4) + \varepsilon_i, \qquad \varepsilon_i \in \{0, -2\}.$$
   - ***Right exterior*** ($p - 2r + 1 \le i \le L - 1$): *only $j_2 \in [2p - L - 2r + 1,\; p - 1] \subset [0, L - 1]$ is in-bounds (since $j_3 = 3p - 2r - i > L - 1$ by $t < \tfrac{1}{2} - f$), with $i + j_2 = 2p - 2r > L - 1$, giving:*
     $$\mathcal{A}(i) = (2L - 2p + 2r - 3) + \varepsilon_i, \qquad \varepsilon_i \in \{0, -2\}.$$
   Consequently, $\mathcal{A}(i)/L$ jumps upward upon entering $I_{\mathrm{anti}}$ by the exact asymptotic amounts:
   $$\Delta_{\mathrm{left}}\!\left(\frac{\mathcal{A}}{L}\right) = +\frac{2(t + f)}{1 + t} + O(p^{-1}), \qquad \Delta_{\mathrm{right}}\!\left(\frac{\mathcal{A}}{L}\right) = +\frac{1 - 2f}{1 + t} + O(p^{-1}).$$

**Proof.**
In $T_L(i)$, setting $j^* = j$ with $r + j^* \equiv -(r + i) \pmod p$ forces $r + j^* + k \equiv -(r + i - k) \pmod p$; in $T_R(i)$, setting $j^* = j + k$ with $r + j^* \equiv -(r + i) \pmod p$ forces $r + j \equiv -(r + i + k) \pmod p$. Away from $0 \pmod p$, each product therefore equals $\chi_p(-1)^2 = +1$. Under $0 < t < \tfrac{1}{2} - f$, $r + L - 1 < 2p$, so $0 \pmod p$ occurs at the unique index $i_0 = p - r$. When $i - k = i_0$ in $T_L(i)$, the paired index $j^* + k$ simultaneously hits $i_0$ (as $-(0) \equiv 0 \pmod p$); symmetrically, when $i + k = i_0$ in $T_R(i)$, the paired index $j = j^* - k$ simultaneously hits $i_0$. Any such zero-residue term contributes $\chi_p(r+i)\chi_p(-(r+i))\sigma_0^2 = \chi_p(-1)$ instead of $+1$, giving $\varepsilon_i = 0$ identically for $p \equiv 1 \pmod 4$. For $p \equiv 3 \pmod 4$, only $k = |i - i_0|$ can touch $i_0$, and whenever $i < i_0$ (including all $i \in I_{\mathrm{anti}}$, where both $j_1$ and $j_2$ are active), $j_1 - (i_0 - i) = (p - 2r - i) - (p - r - i) = -r < 0$ is strictly out of bounds, so only $j_2$ can hit $i_0$ (while for $i > i_0$, only $j_2$ is active). Thus at most one $(k, j^*)$ pair ever touches $i_0$, giving $\varepsilon_i \in \{0, -2\}$.

For $0 \le i \le L - 1$, the congruence $j \equiv -2r - i \pmod p$ has solutions $j_m = mp - 2r - i$. Since $j_0 = -2r - i < 0$ (as $r \ge 1$) and $j_3 = 3p - 2r - i \ge 3p - 2r - (L - 1) = (2 - 2f - t)p + O(1) > (1 + t)p = L$ (as $t < \tfrac{1}{2} - f \implies 2 - 2f - 2t > 1$), the only solutions that can ever lie in $[0, L - 1]$ are $j_1 = p - 2r - i$ and $j_2 = 2p - 2r - i$. Note that $i = j_1 \iff 2i = p - 2r$ has no integer solution (as $p$ is odd), while $i = j_2 \iff i = p - r = i_0$; thus $j^* \ne i$ for every $i \ne i_0$.

For any valid $j^* \in \{j_1, j_2\} \cap [0, L - 1]$:
- $(k, j^*)$ belongs to $T_L(i)$ iff $1 \le k \le \min(i, L - 1 - j^*)$, with the single lag $k = i - j^*$ excluded iff $i > j^*$ (and $i - j^* \le \min(i, L - 1 - j^*)$, which always holds when $0 \le j^* < i$).
- Symmetrically, in $T_R(i)$, setting $r + j + k \equiv -(r + i) \pmod p$ and writing $j^* = j + k \in \{j_1, j_2\}$ gives $1 \le k \le \min(L - 1 - i, j^*)$, with the single lag $k = j^* - i$ excluded iff $j^* > i$ (and $j^* - i \le \min(L - 1 - i, j^*)$, which always holds when $i < j^* \le L - 1$).

Thus, for every $j^* \ne i$, **exactly one** of the two sums ($T_L$ if $j^* < i$, $T_R$ if $j^* > i$) has one identity-overlap lag excluded, reducing the raw count $\min(i, L - 1 - j^*) + \min(L - 1 - i, j^*)$ by exactly $1$:
- *Left exterior* ($0 \le i \le 2p - L - 2r$): only $j_1 \in [L - p,\; p - 2r]$ is in-bounds, and $i + j_1 = p - 2r < L - 1$, giving $(i + j_1) - 1 = p - 2r - 1$ (for $i \ne j_1$).
- *Inside $I_{\mathrm{anti}}$* ($2p - L - 2r + 1 \le i \le p - 2r$): since $j_1 = p - 2r - i \le p - 2 < L - 1$ and $j_2 = 2p - 2r - i \ge 2p - L - 2r + 1 > 0$, both $j_1 \in [0, L - p - 1]$ and $j_2 \in [p, L - 1]$ lie in $[0, L - 1]$ iff $i \in I_{\mathrm{anti}}$ (and both are strictly $\ne i$ since $I_{\mathrm{anti}} \subset [L-p, p-1]$ under $t < \tfrac{1}{2} - f$). Summing $((i + j_1) - 1) + ((2L - 2 - j_2 - i) - 1) = 2L - 4 - (j_2 - j_1) = 2L - p - 4$ identically across $I_{\mathrm{anti}}$.
- *Right exterior* ($p - 2r + 1 \le i \le L - 1$): only $j_2$ is in-bounds, and $i + j_2 = 2p - 2r > L - 1$, giving $(2L - 2 - (2p - 2r)) - 1 = 2L - 2p + 2r - 3$ (for $i \ne j_2$).

Subtracting inside minus outside and dividing by $L = (1 + t)p + O(1)$ yields the exact asymptotic jumps $\Delta_{\mathrm{left}}(\mathcal{A}/L) = +\frac{2(t+f)}{1+t} + O(p^{-1})$ and $\Delta_{\mathrm{right}}(\mathcal{A}/L) = +\frac{1-2f}{1+t} + O(p^{-1})$. $\square$

**Remark 4.1 (Direct Generalization to Modified Jacobi Sequences of Period $N = pq$).**
Let $N = pq$ be a product of two distinct odd primes $p < q$, define $\chi_{pq}(n) = \left(\frac{n}{p}\right)\left(\frac{n}{q}\right)$ for $\gcd(n, N) = 1$, and let $S = (s_0, \dots, s_{L-1})$ be an appended shifted modified Jacobi sequence of period $N$, shift $r = \lfloor f N \rfloor$, and length $L = \lfloor (1 + t) N \rfloor$ defined by $s_i = \chi_{pq}(r+i)$ whenever $\gcd(r+i, N) = 1$, and constant signs $(s_p, s_q, s_0) \in \{-1, +1\}^3$ on zero divisors. For every coprime index $i$ ($\gcd(r+i, N) = 1$), $\chi_{pq}(-x) = \chi_{pq}(-1)\chi_{pq}(x)$ with $\chi_{pq}(-1)^2 = +1$ holds on all units modulo $N$, while at most $O(L(p^{-1} + q^{-1}))$ lags $k$ in $\mathcal{P}_{\mathrm{anti}}(i)$ touch a zero divisor. Dividing by $L$, the normalized pairing sum $\mathcal{A}(i)/L$ obeys Theorem 2 with $p$ replaced by $N = pq$ up to $O(p^{-1} + q^{-1})$, which vanishes as $p, q \to \infty$. Likewise, for any coprime index ($\gcd(r+i, N) = 1$), extending the Fourier completion of $A_i$ in Proposition 1 to $N = pq$ gives $2 A_i / L = O(N^{-1/2}\log N + p^{-1} + q^{-1})$: excluding the $O(L(p^{-1}+q^{-1}))$ zero-divisor lags, each frequency $1 \le \ell < N$ factors via the Chinese Remainder Theorem into prime-modulus sums, bounded by $2\sqrt{p}\cdot 2\sqrt{q} = 4\sqrt{N}$ when $\gcd(\ell, N) = 1$ (Weil's hybrid bound) and by $O(\sqrt{q})$ or $O(\sqrt{p})$ when $p \mid \ell$ or $q \mid \ell$ (where the factor with trivial additive character evaluates to $-\left(\frac{-1}{\cdot}\right) = O(1)$ since $\gcd(r+i, N) = 1$).

---

## 5. Proposition 1 (Conditional Mesoscopic Barrier Cliff) & Corollary 1.1

To separate unconditionally proved algebra (Theorem 2) from the residual-continuity hypothesis, we state the resulting barrier cliff as a conditional proposition.

**Proposition 1 (Conditional Discontinuous Barrier Cliff).** *For any one-sided mesoscopic averaging window of width $h = h(p)$ satisfying $1 \ll h \ll p$ (e.g., $h = \lfloor L^{2/3} \rfloor$) placed immediately left ($\overline{g}_-(m) = \frac{1}{h}\sum_{i=m-h}^{m-1} g(i)$) versus immediately right ($\overline{g}_+(m) = \frac{1}{h}\sum_{i=m}^{m+h-1} g(i)$) of an integer cut $m$, define at the exact non-straddling boundary indices $m_{\mathrm{left}} = 2p - L - 2r + 1$ and $m_{\mathrm{right}} = p - 2r + 1$ of $I_{\mathrm{anti}} = [m_{\mathrm{left}},\, m_{\mathrm{right}} - 1]$ the inward-minus-outward jumps $\Delta_{\mathrm{left}}(\overline{g}) = \overline{g}_+(m_{\mathrm{left}}) - \overline{g}_-(m_{\mathrm{left}})$ and $\Delta_{\mathrm{right}}(\overline{g}) = \overline{g}_-(m_{\mathrm{right}}) - \overline{g}_+(m_{\mathrm{right}})$. **Assuming** that the non-paired residual local average $\overline{\mathcal{R}}/L$ has zero jump discontinuity across $m_{\mathrm{left}}$ and $m_{\mathrm{right}}$, the one-sided local mean flip barrier $\overline{\Delta E}/(4L)$ drops discontinuously upon entering $I_{\mathrm{anti}}$ by:*
$$\Delta_{\mathrm{left}}\!\left(\frac{\overline{\Delta E}}{4L}\right) = -\frac{2(t + f)}{1 + t} + o(1), \qquad \Delta_{\mathrm{right}}\!\left(\frac{\overline{\Delta E}}{4L}\right) = -\frac{1 - 2f}{1 + t} + o(1).$$

**Proof (Conditional on Continuity of $\overline{\mathcal{R}}/L$).**
By Lemma 1 and $\mathcal{I}(i) = L - 1$, we have $\Delta E(i)/(4L) = -\mathcal{A}(i)/L - \mathcal{R}(i)/L + 2 A_i / L$. The single zero-residue index $i_0 = p - r$ lies at distance $r = \Theta(p)$ outside $I_{\mathrm{anti}}$, so it never enters either mesoscopic edge window for large $p$. For every $i$ in these edge windows, $M_i = \min(i, L - 1 - i) \le L/2 < p$, so at most $2$ lags $k \in [1, M_i]$ satisfy $r + i \pm k \equiv 0 \pmod p$ (contributing $O(1)$ to $A_i$). On the remaining lags, replacing $\chi_p$ by the multiplicative Legendre symbol $\left(\frac{\cdot}{p}\right)$ and applying Fourier completion yields
$$A_i = \sum_{k=1}^{M_i} \left(\frac{(r+i)^2 - k^2}{p}\right) + O(1) = \frac{1}{p}\sum_{\ell=0}^{p-1} \left(\sum_{k=1}^{M_i} e\!\left(-\frac{\ell k}{p}\right)\right)\!\left(\sum_{n=0}^{p-1} \left(\frac{(r+i)^2 - n^2}{p}\right) e\!\left(\frac{\ell n}{p}\right)\right) + O(1).$$
For $\ell = 0$, the complete quadratic character sum equals $-\left(\frac{-1}{p}\right) = O(1)$ (contributing $O(M_i/p) = O(1)$). For each $1 \le \ell \le p - 1$, since $(r+i)^2 - n^2$ has $d = 2$ distinct roots $\pm(r+i) \not\equiv 0 \pmod p$ (as $i \ne i_0$) and $\ell n$ has degree $m = 1$, Weil's bound for **hybrid multiplicative–additive character sums** (W. M. Schmidt, *Equations over Finite Fields: An Elementary Approach*, LNM 536, Springer-Verlag, 1976, Ch. II, Theorem 2G, p. 45) bounds the inner sum uniformly by $(d + m - 1)\sqrt{p} = 2\sqrt{p}$. Summing $\sum_{\ell=1}^{p-1} \left|\sum_{k=1}^{M_i} e(-\ell k/p)\right| \ll p \log p$ yields $|A_i| = O(\sqrt{p}\log p)$, hence $2 A_i / L = O(p^{-1/2}\log p) \to 0$ uniformly across both edge windows. Combining this with Theorem 2 and the continuity assumption on $\overline{\mathcal{R}}/L$ yields the stated jumps. $\square$

**Evidence for Continuity of $\overline{\mathcal{R}}/L$:**
Once $\mathcal{P}_{\mathrm{id}}(i)$ and $\mathcal{P}_{\mathrm{anti}}(i)$ are removed, no 1D diagonal pairing congruence enters or exits at $m_{\mathrm{left}}$ or $m_{\mathrm{right}}$, and the integration domains of $T_L(i)$ and $T_R(i)$ vary smoothly (linearly) with $x \in (0, 1)$. Because $\overline{\mathcal{R}}/L \approx -1.585$ is an $O(1)$ smooth background (larger in magnitude than $\mathcal{A}/L$, rather than vanishing), direct exact disjoint decomposition across **six primes covering both classes** in `verify_theorem.py` confirms $\max|\mathcal{A}(i) - \mathcal{A}_{\mathrm{theo}}| = 0$ for all four $p \equiv 1 \pmod 4$ primes and $\max|\mathcal{A}(i) - \mathcal{A}_{\mathrm{theo}}| = 2$ for both $p \equiv 3 \pmod 4$ primes (matching $\varepsilon_i \in \{0, -2\}$), alongside continuity of $\overline{\mathcal{R}}/L$ up to finite-size $O(h^{-1/2})$ fluctuations:
- $p = 2{,}017$ ($1 \bmod 4$, $h = 116$): $\max|\mathcal{A} - \mathcal{A}_{\mathrm{theo}}| = 0$, $|\Delta_L(\overline{\mathcal{R}}/L)| = 0.0181$, $|\Delta_R(\overline{\mathcal{R}}/L)| = 0.0341$.
- $p = 5{,}003$ ($3 \bmod 4$, $h = 289$): $\max|\mathcal{A} - \mathcal{A}_{\mathrm{theo}}| = 2$, $|\Delta_L(\overline{\mathcal{R}}/L)| = 0.0178$, $|\Delta_R(\overline{\mathcal{R}}/L)| = 0.0353$.
- $p = 5{,}009$ ($1 \bmod 4$, $h = 289$): $\max|\mathcal{A} - \mathcal{A}_{\mathrm{theo}}| = 0$, $|\Delta_L(\overline{\mathcal{R}}/L)| = 0.0126$, $|\Delta_R(\overline{\mathcal{R}}/L)| = 0.0136$.
- $p = 10{,}009$ ($1 \bmod 4$, $h = 482$): $\max|\mathcal{A} - \mathcal{A}_{\mathrm{theo}}| = 0$, $|\Delta_L(\overline{\mathcal{R}}/L)| = 0.0208$, $|\Delta_R(\overline{\mathcal{R}}/L)| = 0.0098$.
- $p = 20{,}011$ ($3 \bmod 4$, $h = 765$): $\max|\mathcal{A} - \mathcal{A}_{\mathrm{theo}}| = 2$, $|\Delta_L(\overline{\mathcal{R}}/L)| = 0.0008$, $|\Delta_R(\overline{\mathcal{R}}/L)| = 0.0001$.
- $p = 20{,}021$ ($1 \bmod 4$, $h = 765$): $\max|\mathcal{A} - \mathcal{A}_{\mathrm{theo}}| = 0$, $|\Delta_L(\overline{\mathcal{R}}/L)| = 0.0140$, $|\Delta_R(\overline{\mathcal{R}}/L)| = 0.0141$.

Moreover, the predicted cliff formulas in Proposition 1 match exact `float64` measurements at $p = 100{,}049$ and $p = 200{,}009$ to within $0.0004\text{--}0.0220$ across all 6 symmetric and asymmetric $(t, f)$ pairs, and match Modified Jacobi pairs up to $L = 210{,}409$ (`433×449`, `439×443`, `431×433`, `443×449`) to within $0.003\text{--}0.014$.

**Corollary 1.1 (Symmetry and Observed $\approx 2:1$ Square Well at the Borwein–Choi–Jedwab Optimum).**
*At the Borwein–Choi–Jedwab optimal relation $4 f^* + 2 t^* = 1$ (Borwein, Choi & Jedwab, 2004, Section 3; Jedwab, Katz & Schmidt, 2013, Theorem 1.1; exact numerical optimum $1 + t^* = 1.0578279\dots$, so $t^* \approx 0.057828$, $f^* = \tfrac{1}{4} - \tfrac{t^*}{2} \approx 0.221086$), the antipodal window simplifies asymptotically to:*
$$I_{\mathrm{anti}} = \left[\frac{p}{2} + O(1),\; L - \frac{p}{2} + O(1)\right], \qquad \text{normalized: } \left[\frac{1}{2(1+t^*)},\; 1 - \frac{1}{2(1+t^*)}\right] \approx [0.4727,\; 0.5273],$$
*centered at the exact sequence midpoint $i / L = \tfrac{1}{2}$ with fractional width $t^*/(1+t^*) \approx 5.47\%$. Both edge cliffs are identical and analytically exact (conditional on Proposition 1):*
$$\Delta_{\mathrm{left}} = \Delta_{\mathrm{right}} = -\frac{1 + 2 t^*}{2(1 + t^*)} \approx -0.5273.$$
*Numerically, the smooth exterior plateau immediately outside $I_{\mathrm{anti}}$ sits at $\overline{\Delta E} / (4L) \approx +1.06$; subtracting the analytical cliff depth $-0.527$ lowers the interior mean to $\approx +0.53$ — an **empirically observed $\approx 2:1$ square-well reduction** in the mean flip barrier.*

---

## 6. Unified Empirical Law 1 (Opposite-Sign Skewness Symmetry for Legendre & Modified Jacobi Sequences)

*(Status: **Empirically established law / conjecture** — unlike Lemma 1, Theorem 1, and Theorem 2, which are proved analytically, a closed-form asymptotic evaluation of the third central moment $\mathbb{E}[(\Delta E(i) - \mu)^3 \mid i \in I_{\mathrm{anti}}]$ remains an open analytical problem.)*

By Theorem 2 and Remark 4.1, antipodal pairings enter quadratically as $\chi_N(-1)^2 = +1$ for both prime Legendre ($N = p$) and composite Modified Jacobi ($N = pq$) sequences. Consequently, $\chi_N(-1) = +1$ and $\chi_N(-1) = -1$ share virtually identical mean ($\approx +0.530$) and standard deviation ($\approx 0.235$) inside $I_{\mathrm{anti}}$.

Exact measurements in `verify_theorem.py` across all 144 primes in $[500, 1500]$, 6 large primes up to $L = 211{,}575$, and large Modified Jacobi pairs up to $L = 210{,}409$ reveal an **asymptotic opposite-sign skewness symmetry** ($N \gtrsim 5 \times 10^4$) governed by the character parity $\chi_N(-1) \in \{+1, -1\}$:
$$\operatorname{Skew}\!\bigl(\Delta E(i) \mid i \in I_{\mathrm{anti}}\bigr) \approx -c \cdot \chi_N(-1), \qquad c \approx 0.38\text{--}0.60.$$
*(At small finite periods $N < 15{,}000$, sample-skewness variance is substantial — e.g., $\operatorname{std} \approx 0.26$ across $[500, 1500]$ and a single wrong-sign finite-$N$ fluctuation at twin prime $41 \times 43$ with $\operatorname{Skew} = -0.102$ in `results/modified_jacobi_analysis.json`.)*

Together with finite-size raw convergence behavior, this clarifies **all three** major steep-descent regimes observed in the literature:
1. **Prime Legendre $p \equiv 1 \pmod 4$ ($\chi_p(-1) = +1$):** Left-skewed ($\operatorname{Skew} \approx -0.46$ to $-0.51$; negative-delta fraction $1.66\%\text{--}2.70\%$ in $I_{\mathrm{anti}}$ vs. $0.23\%\text{--}0.32\%$ for $p \equiv 3 \pmod 4$ at fixed $\sigma_0 = -1$, or $2.61\%$ vs. $0.16\%$ [$16.4\times$] at optimal $\sigma_0$ across `[500, 1500]`). Under uniform $(t^*, f^*)$ steepest descent, $>99.5\%$ (typically $100\%$) of all non-zero-residue flips fall strictly inside $I_{\mathrm{anti}}$ (`57/57` at $L=52{,}913$, pure-`int64` direct-sum verified; `120/120` at $L=105{,}834$; `201/202` at $L=158{,}675$; `303/303` at $L=211{,}575$, raising $F = 6.3379 \to 6.3762$, $\Delta F = +0.0383$), explaining **Baden (2011)'s $\approx 6.3758$ steep-descent Legendre limit** while localizing active flips into a $5.47\%$ window ($\approx 18.3\times$ reduction). By contrast, Legendre $p \equiv 3 \pmod 4$ (`p = 200,003`) makes only `26` non-zero flips (`+1` zero-residue flip; $\Delta F = +0.0020$).
2. **Opposite-Class & Twin-Prime Modified Jacobi $p \not\equiv q \pmod 4$ ($\chi_{pq}(-1) = -1$):** Every twin-prime pair ($q = p + 2$) forces one prime $\equiv 1 \pmod 4$ and one $\equiv 3 \pmod 4$, hence $\chi_{pq}(-1) = -1$ and positive asymptotic skewness ($+0.38\text{ to }+0.50$). Two separate effects keep these sequences below same-class Jacobi: first, a large finite-size $O(1/p)$ raw merit-factor deficit ($F_{\mathrm{BCJ}} - F_{\mathrm{raw}} \approx 47/p$, e.g. $-0.202$ at $227\times 229$ and $-0.109$ at $431\times 433$, explaining most of why $F_{\mathrm{wf}} = 6.257$ sits below $6.342$); second, while they are not rigidly frozen like Legendre $3 \bmod 4$ (making `166–177` total flips, or `154–176` non-zero-divisor flips, at $L \approx 2\times 10^5$, $\Delta F \approx +0.021\text{--}0.024$), their steep-descent uplift is still $\sim 4.5\times$ weaker than same-class Jacobi.
3. **Same-Class Modified Jacobi $p \equiv q \pmod 4$ ($\chi_{pq}(-1) = +1$, both $(1,1)$ and $(3,3) \pmod 4$):** Converges rapidly to $F_{\mathrm{raw}} \approx 6.342$, exhibits the **exact same** antipodal square-well cliff ($\Delta_L, \Delta_R \approx -0.521$ to $-0.531$ vs. theoretical $-0.5273$ at $L \approx 205{,}700$) AND negative skewness ($\operatorname{Skew} = -0.597$ for $433\times 449$, $-0.542$ for $439\times 443$), **plus** $p$- and $q$-periodic sub-lattice negative-delta outliers in the exterior $[0.25, 0.47] \cup [0.53, 0.75]$ (`69`–`87` exterior flips alongside `211`–`237` interior flips at $L \approx 205{,}700$), yielding $\Delta F \approx +0.106$ and driving post-descent merit factors to **$F = 6.4468\text{--}6.4491$** — explaining both the necessity of $p \equiv q \pmod 4$ and the structural mechanism behind **Baden (2011)'s $\approx 6.4382$ modified-Jacobi limit**.
