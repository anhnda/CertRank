# certrank_bench: benchmark exact giai đoạn A (§10.2)

## Thay đổi ở v0.5

**Branch & bound có certificate** cho $\min_{|S|=k}R(S)$ (sup/suff), kết quả ghi vào file mới `per_bnb.csv`. Quy trình cho mỗi $k$:
1. Tính lower bound rẻ cho **mọi** $|S|=k$:
   - `bnb{m}`: $\mathrm{LB}=\max\{R_m,[s]_+\}$, cần witness và $g$ trên mọi tập cỡ $k$;
   - `bnbp{m}`: $\mathrm{LB}=R_m$, chỉ cần witness.
2. Verify ứng viên theo LB tăng dần. Verify nghĩa là query toàn bộ face, để biết $R(S)$ chính xác.
3. Dừng khi LB kế tiếp $\ge$ $R$ tốt nhất đã verify. Lúc đó tập tốt nhất **tối ưu, có certificate**.

Các cột của `per_bnb.csv`:
- `q_base`: chi phí LB;
- `q_final`: tổng chi phí để certify tối ưu chính xác;
- `n_verified`: số face đã verify;
- `gap@q{B}`, `reg@q{B}`: certified gap và regret thật tại ngân sách $B\cdot2^n$ (tính anytime);
- `reg_final`: phải bằng 0, đây là sanity check.

`aggregate.py` có thêm mục BRANCH & BOUND. `compare_runs.py` thêm các dòng `bnb*` vào bảng PIPELINE.

## Thay đổi ở v0.4

Thêm hai method chọn tập bằng deletion witness. Chỉ có trong context sup/suff, với mỗi $m$ trong `--c28-m`:
- **`hs{m}`**: $A_k=\arg\min_{|S|=k}R_m(S)$, tức hitting set offline, tie phá bằng $s$. Đây là tập riêng cho từng $k$, **không lồng nhau**, nên các cột $B$ và vi phạm ▷ để NaN. Certificate của chính tập này là $R(A_k)-R_m(A_k)$.
- **`hsg{m}`**: greedy trên $R_m$, tie phá bằng $s$. Bản này cho ra ranking lồng nhau.
- Chi phí chọn (`q_select`): $\sum_{r\le m}\binom nr$ witness, cộng với các mask $g$ cần để phá tie.
- Hai method này tự xuất hiện trong mọi bảng, so sánh paired, mục CERTIFICATE TỐT NHẤT, mục PIPELINE và trong `compare_runs.py`.
- Đây là đối ngẫu AXp/CXp (C27) dùng làm thuật toán chọn, đã biết trong formal XAI. Mục đích ở đây là đo đánh đổi giữa chi phí và regret, không phải đóng góp mới.

## Thay đổi ở v0.3

- **Certificate tốt nhất** (sup/suff): `cert_best` $=\min\{U,\ \text{C23}_{\rm cert},\ \text{C23}_{\rm oracle},\ \text{C28}_m,\ \text{C28p}_m\}$. Min của các upper bound hợp lệ vẫn là upper bound hợp lệ. Đi kèm:
  - `cert_best_q`: chi phí của certificate đạt min;
  - `cert_best@q{B}`: certificate tốt nhất trong số các certificate có chi phí $\le B\cdot2^n$.
  - Chi phí $U$ và C23-cert tính là $2^n$, vì cần toàn bộ ma trận $e$.
- **Chi phí chọn tập**, cột `q_select`, chỉ theo dõi cho greedy:
  - greedy trên insertion (`greedy@ins`) cần $1+\sum_{j<k}(n-j)$ mask;
  - greedy trên supremum (`greedy`) cần $2^n-1$ mask ngay từ $k=1$, vì $R(\{t\})$ đòi $g$ trên mọi superset.
  - Các method khác được tính là cần cả bảng.
- **Pipeline**, cột `q_pipe_c28p_m{m}`: chọn bằng greedy, rồi certify $\mathrm{Reg}_R(A)$ bằng C28 thuần. Chi phí là hợp (không đếm trùng) của các mask dùng để chọn, face của $A$ và các deletion witness.
- `aggregate.py` có thêm hai mục: CERTIFICATE TỐT NHẤT và PIPELINE.
- `compare_runs.py` có thêm **so sánh paired gộp qua các cấu hình** (bootstrap phân tầng theo cấu hình), kèm số cấu hình mà khác biệt có ý nghĩa riêng, và bảng pipeline.

## Thay đổi ở v0.2

- **Dùng chung certificate cho suff và nec.** Dựa trên identity $M_{\rm nec}=M_{\rm suff}$. Identity này vẫn được kiểm tra lại trên từng ảnh qua các cột `sup_identity_resid` và `ins_identity_resid`.
- **Greedy phá tie bằng semantics còn lại** (sup thì phá tie bằng $s$, ins thì bằng $R$). Lý do: $R$ có plateau. Bản cũ vẫn giữ để so sánh, tên là `greedy_idx` (chỉ có trên sup).
- **C28 thuần deletion**, cột `c28p_m{m}` $=R(A)-\min_{|S|=k}R_m(S)$. Phần lower bound chỉ cần $\sum_{r\le m}\binom nr$ mask.
- **Đếm query** cho sup/suff, đơn vị là số mask nhị phân phân biệt: `q_RA` (face của $A$), `q_c23o`, `q_c28p_m*`, `q_c28_m*`. Riêng $U$ cần ma trận $e$ đầy đủ, khoảng $2^n-1$ query.
- **Regime** $k_\epsilon=\min\{k:R_k^*\le\epsilon\}$ (cột `k_eps`). `aggregate.py` có thêm:
  - bảng regret trong regime $1\le k\le k_\epsilon$ và theo từng $k$;
  - so sánh paired theo ảnh kèm **bootstrap 95% CI**;
  - độ rộng bound và chi phí query theo $k$;
  - bảng $R_k^*$, overshoot, $c_k$ theo $k$;
  - hình `plot_semantics_vs_k.png`.
- **Thí nghiệm độ nhạy:** `scripts/run_sensitivity.sh` (τ × baseline) và `scripts/compare_runs.py`.

Kết quả của v0.1 vẫn đọc được bằng `aggregate.py` mới (`k_eps` sẽ được tính lại). Nhưng các cột mới chỉ có khi chạy lại `run_benchmark.py`, mất khoảng 15 s cho 50 ảnh.

Code cho §10 của báo cáo *Certification-Based Feature Ranking*. Gồm ba phần: (0) kiểm chứng độc lập các construction số, (1) thư viện set function trên bảng $2^n$, (2–4) sinh ground truth nhị phân từ classifier thật, chạy benchmark rồi tổng hợp kết quả. Viết bằng Torch.

> **Code chưa được chạy lần nào** (bạn yêu cầu tự chạy). Hãy chạy Bước 0 và Bước 1 trước. Nếu có FAIL hoặc lỗi, gửi lại nguyên output.

## Cấu trúc

```
certrank_bench/
├── certrank/
│   ├── setfn.py         # bảng 2^n, superset-min transform, R/s/h, M & e, ▷, Shapley/Banzhaf,
│   │                    #   minimal sets (AXp/CXp), r_ε, deletion-witness lower bound (C28), chẩn đoán
│   ├── certificates.py  # U(A) (assignment), B(π), safest-first C1, subset DP cho W* (P2)
│   ├── rankers.py       # greedy, LIME (exact), occlusion, single, AXp/CXp, random
│   ├── oracle.py        # model torchvision, superpixel (grid/SLIC), D_x, τ, đánh giá 2^n mask
│   └── metrics.py       # phân tích 1 ảnh: 2 semantics × 2 objectives × ~12 rankings × mọi k
├── scripts/
│   ├── verify_toys.py   # Bước 0
│   ├── build_tables.py  # Bước 2
│   ├── run_benchmark.py # Bước 3
│   └── aggregate.py     # Bước 4
└── tests/test_core.py   # Bước 1 (so với brute force)
```

## Cài đặt

Cần Python ≥ 3.10.

```bash
# 1) cài torch + torchvision đúng bản CUDA của máy (xem pytorch.org), ví dụ:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# 2) phần còn lại
pip install -r requirements.txt
```

Không cần `pip install` package này. Các script tự thêm thư mục gốc vào `sys.path`. Mọi lệnh dưới đây chạy từ thư mục `certrank_bench/`.

## Bước 0: kiểm chứng toy constructions (không cần GPU, vài giây)

```bash
python scripts/verify_toys.py
```

Script này kiểm tra lại từng claim số trong báo cáo: D2, D2-S, D2(c), D3, G1 (D3×3/2 và synergy game), G2-A/G2-B, ví dụ semantics §5.4, họ P/Q và C10. Với D3, nó kiểm tra gains theo tầng, $d_{ij}$, $(\min d,\max d)$ của 10 cặp, relation tại (2,2), optimum, Shapley/Banzhaf bằng `Fraction`, ma trận $e$, C1, profile $U$, và tính duy nhất của ranking có $B\le2$ (duyệt cả 120 hoán vị) cùng $W^*=B^*=2$.

Mong đợi: `TỔNG: ... PASS, 0 FAIL`. Một FAIL có thể là bug code, hoặc claim trong báo cáo sai. Để phân biệt: nếu Bước 1 pass hết thì khả năng cao là claim sai.

Không phủ: Q8′ (báo cáo không đủ chi tiết để dựng lại) và D2(c) stratified (đang [MỞ]).

## Bước 1: test thư viện lõi

```bash
pytest -q tests
```

Test so superset-min, ma trận M, Shapley, $U(A)$ (brute force qua mọi $B$ và mọi song ánh), C1, DP, minimal sets, C28, $r_\epsilon$ với brute force. Test cũng kiểm tra $\mathrm{Reg}_k\le U_k$ trên set function **không monotone**, và chạy end-to-end `analyze` để kiểm tra mọi bound ≥ regret và các identity C22-A/C25 có residual ≈ 0.

## Bước 2: sinh bảng ground truth

Chuẩn bị một thư mục ảnh tự nhiên, ví dụ vài chục ảnh ImageNet val, vì model mặc định pretrained trên ImageNet.

```bash
# chạy thử nhanh: 3 ảnh, lưới 3x3 (n=9; có cả DP cho W*)
python scripts/build_tables.py --images data/images --out runs/tables_try \
    --seg grid --grid 3x3 --limit 3 --preview

# cấu hình chính: n = 12
python scripts/build_tables.py --images data/images --out runs/tables_grid12 \
    --seg grid --grid 3x4 --baseline blur --tau logit --preview

# SLIC, số segment trong [10, 14]
python scripts/build_tables.py --images data/images --out runs/tables_slic \
    --seg slic --n 12 --n-min 10 --n-max 14 --preview
```

Mỗi ảnh ra một file `<tên>.pt` chứa `g` (độ dài $2^n$), `seg`, `target`, `tau`, `baseline`… `--preview` ghi thêm `<tên>_seg.png` có đánh số segment, dùng để đối chiếu ranking với ảnh.

Tham số quan trọng (mỗi lựa chọn là một instance $(D_x,\tau)$ khác nhau, nên báo cáo kết quả riêng):

| flag | lựa chọn | ghi chú |
|---|---|---|
| `--baseline` | blur / mean / gray / black | định nghĩa $D_x$ |
| `--tau` | logit / prob / logprob / margin | CRI chỉ bất biến theo reparam của $z$, **không** theo $\tau$: đổi $\tau$ làm $e$ và ranking thay đổi |
| `--seg` | grid / slic | grid cho $n$ cố định, dễ gộp theo $k$ |
| `--model` | tên torchvision bất kỳ | lần đầu sẽ tải weights (cần mạng) |
| `--amp` | tắt mặc định | bật thì nhanh hơn nhưng nhiễu số có thể tạo tie/vi phạm giả |

Thời gian (ước lượng, chưa đo): một ảnh cần $2^n$ forward, tức 4096 khi $n=12$ và 16384 khi $n=14$. ResNet-50 trên GPU tầm trung mất khoảng 2–10 s mỗi ảnh. Trên CPU sẽ chậm hơn rất nhiều.

## Bước 3: chạy benchmark

```bash
python scripts/run_benchmark.py --tables runs/tables_grid12 --out runs/results_grid12
```

Các flag: `--eps-frac` (mặc định 0.1), `--eta-fracs 0,0.01,0.05,0.1`, `--c28-m 1,2,3`, `--dp-max-n 10`. Mọi ngưỡng là **tỉ lệ của** `scale` $=R(\emptyset)=b-\min_S g(S)$, tính riêng cho từng ảnh.

Thời gian (ước lượng): phần đắt nhất là $U_k$ (assignment trên mọi $B$). Khi $n=9$–10 mất vài giây mỗi ảnh (có DP), $n=12$ khoảng 5–15 s, $n=14$ khoảng 30–90 s. CSV được ghi lại sau mỗi ảnh nên dừng giữa chừng vẫn giữ kết quả.

## Bước 4: tổng hợp

```bash
python scripts/aggregate.py --results runs/results_grid12
```

Script in ra:
1. **SANITY**: mọi con số phải bằng 0. Gồm vi phạm $U_k<\mathrm{Reg}_k$; bound C22, C23, C28, C25 nhỏ hơn regret; residual của identity C22-A và C25; $c_k$ nằm ngoài $[\min h, h(S_I^*)]$. Khác 0 tức là có bug hoặc claim sai, cần báo lại.
2. Regret, $U$, slack, tỉ lệ đạt tối ưu theo (semantic, objective, method).
3. $B(\pi)$, $W(\pi)$, số vi phạm ▷ theo từng $\eta$.
4. Supremum/sufficiency: độ rộng các bound (C22, C23 hai biến thể, C28 theo $m$), $h(A)$, $r_\epsilon$.
5. Semantics theo $k$: $c_k$, $\omega_k$, tỉ lệ optimum của hai semantics trùng nhau.
6. Theo ảnh: $\mu$, vi phạm monotone/submodular, thống kê relation ▷.

Đầu ra gồm `summary_*.csv`, `plot_reg_norm_vs_k.png`, `plot_U_norm_vs_k.png`.

## Bước 5: thí nghiệm độ nhạy (τ × baseline)

```bash
IMAGES=data/images LIMIT=50 bash scripts/run_sensitivity.sh
# hoặc chỉ một phần lưới:
TAUS="logit margin" BASES="blur gray" bash scripts/run_sensitivity.sh
```

Mặc định là 3 τ (logit, margin, prob) × 3 baseline (blur, mean, gray) = 9 cấu hình, chung tập ảnh và lưới 3×4. Kết quả nằm trong `runs/sens/results_<tau>_<baseline>/`. Bảng so sánh nằm ở `runs/sens/compare/compare.txt` và các file `compare_*.csv`.

Nếu không có bash (Windows), chạy tay từng cấu hình bằng `build_tables.py`, `run_benchmark.py`, `aggregate.py`, rồi:

```bash
python scripts/compare_runs.py --runs runs/sens/results_logit_blur runs/sens/results_margin_blur ... --out runs/sens/compare
```

Khi đọc kết quả `prob`: overshoot bị chặn bởi $1-p(x)$ do saturation. Overshoot nhỏ ở cấu hình này **không** có nghĩa là hiện tượng biến mất.

## Các file CSV

- `per_k.csv`: một dòng cho mỗi (ảnh, sem, obj, method, k). Cột chính: `loss, opt, reg, U, slack, *_norm, is_opt, cert_ok`.
  - Thêm cho `sup/suff`: `h_A, reg_ins, U_ins, c22, c22a_resid, c23_cert, c23_oracle, c28_m*, r_eps`.
  - Thêm cho `sup/nec`: `h_kept, reg_ins, c_del, c25, c25a_resid`.
- `per_rank.csv`: một dòng cho mỗi ranking. Cột: `ranking` (chuỗi id segment), `B, W, max_reg, n_opt_k, strict_viol@η`.
- `per_image.csv`: một dòng cho mỗi ảnh. Cột: `mu_binary, mono_*, lambda_*, supmod_*`, thống kê ▷ (`*_strict@η, *_acyclic@η, *_weak@η`), `*_Bstar`, `*_Wstar` (khi $n\le$ dp-max-n), số AXp/CXp.
- `per_image_k.csv`: một dòng cho mỗi (ảnh, k). Cột: `R_opt, s_opt, c_k, omega_k, h_at_SI, same_opt_set`.

## Đối chiếu với báo cáo

| Code | Báo cáo |
|---|---|
| `semantics_from_g`: `R = b − superset_min(g)` | $R(S)=b-\inf_{z_S=1}G$, **bản nhị phân** |
| `s = b − g`, `h = R − s` | §1.4 |
| `exchange_matrix`: `M[i,j]` | $b_{ij}$; $a_{ij}$ = `M[j,i]`; $e_{ij}$ = `[M[i,j]]_+` |
| `strict_relation(M, η, κ)` | $i\triangleright_{\eta,\kappa}j$ |
| `CertificateComputer.upper(A)` | $U(A)=\max_{\|B\|=k}C(A,B)$; profile $U_k(\pi)$ |
| `bottleneck`, `safest_first`, `optimal_W_dp` | $B(\pi)$, C1, subset DP cho P2 |
| obj `nec`: `L'(D) = −L(N∖D)` | deletion objective §5.5 (máy móc certificate áp lên $L'$) |
| `c22`, `c22a_resid` | C22, C22-A |
| `c23_cert` / `c23_oracle` | C23 với $\overline M_k=g(A)+U_I(A)$ / với $\max g$ chính xác; cả hai dùng $\overline R_A=R(A)$ chính xác |
| `c28_m{m}` | C28 với $\overline U_A=R(A)$, $\underline B_k$ từ witness deletion bậc $\le m$ (C26) |
| `c25`, `c25a_resid` | C25 |
| `r_eps` | bậc redundancy $r_\epsilon(A)$ |
| `mu_binary` | $\mu_{\rm anc}=\mu^*$ trên mask nhị phân |
| `lambda_R/I` | $\max$ sai phân bậc hai dương (vi phạm DR). **Đối chiếu với định nghĩa $\lambda$ trong notes của bạn** |
| method `greedy@ins`, `cert@ins` | ranking tính trên insertion, đánh giá trên supremum |

## Các quyết định thiết kế bạn nên biết (đổi được)

- **Ground truth chỉ là nhị phân.** $R$ ở đây là sup trên các đỉnh, nên chỉ là lower bound của $R$ liên tục. Đây đúng là caveat ghi ở §10.2.
- **AXp/CXp → ranking:** score$_i=\sum_{S\ \text{minimal}\ni i}1/|S|$. Báo cáo chưa chốt quy tắc này. Sửa ở `rankers.explanation_scores`.
- **LIME:** dùng kernel của `lime_image` nhưng tính chính xác trên toàn bộ $2^n$ mask (không có nhiễu sampling), hồi quy trên $g$. Cùng một ranking dùng cho cả hai semantics.
- **Shapley/Banzhaf/occlusion/single/AXp/CXp** tính trên game của semantic tương ứng ($v_R$ hoặc $v_I$).
- **Tie-break:** index nhỏ hơn thắng. C1 tie-break thêm theo tổng hàng $e$.
- **Không có:** estimator anytime (§10.3) và thực nghiệm số chiều cao (§10.4). Theo kế hoạch, hai phần này làm sau khi có kết quả giai đoạn A.

## Chạy xong thì gửi lại

Output của `verify_toys.py`, `pytest`, và `aggregate.py` (kèm `summary_*.csv` và hai hình) là đủ để phân tích tiếp.
