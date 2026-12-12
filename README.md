# certrank_bench: benchmark exact giai đoạn A (§10.2)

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
