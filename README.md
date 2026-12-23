# causalcache-lab — Cache theo hậu quả task-space: suffix hấp thụ hay khuếch đại lỗi?

Lab mô phỏng chính xác (thư viện chuẩn Python, số học `Fraction`) lấy cảm hứng từ
Zhou et al., *CausalCache: Aligning Computation with Action in Diffusion
Policies* (arXiv:2612.36088, nộp 22/12/2026). **Chỉ abstract được đọc**: mô hình
dưới đây là tái dựng tường minh của lab, không phải hệ thống của tác giả; số
liệu RoboTwin2 (76,7% block reuse, nhanh 3,94 lần) **không** được tái lập ở
đây. Mọi con số trong README đều do benchmark của repo này tính ra.

## Mô hình lab

- Policy khuếch tán chạy T bước khử nhiễu × L lớp = N block theo thứ tự cố
  định (step-major). Mặt nạ cache chọn block nào tái dùng feature cũ thay vì
  tính lại, dưới ngân sách reuse cố định K.
- Trạng thái lỗi x (không gian lệnh khớp) tiến triển từng block:
  **tính lại** block i: `x ← ρᵢ·x` (block tươi hấp thụ lỗi đến nếu ρ<1, khuếch
  đại nếu ρ>1); **cache** block i: `x ← x + dᵢ` (feature cũ tiêm độ trôi dᵢ,
  lỗi đến đi qua nguyên vẹn). Lỗi pose đầu cuối `y = J·x`, mục tiêu
  `‖y‖²` exact.
- Dạng đóng (kiểm chứng đối chiếu recurrence): `x_N = Σ_{i cache} dᵢ ·
  Π_{j>i, j tính lại} ρⱼ` — độ trôi của một block cache chỉ bị suy giảm bởi
  các block **tính lại phía sau** nó. Độ giống feature chỉ thấy `‖dᵢ‖`; chi
  phí task-space thấy thêm tích suffix và hướng Jacobian.
- Chính sách so sánh cùng ngân sách K: greedy theo độ giống feature, greedy
  theo chi phí can thiệp một block (cache riêng block đó, tính lại còn lại),
  greedy nhân quả tuần tự (mỗi lần thêm cache có chi phí biên exact nhỏ nhất),
  tinh chỉnh cặp bằng hoán đổi (swap refinement), và **oracle liệt kê mọi mặt
  nạ**. Kịch bản hiệu chuẩn: một block "nóng" vọt ×6 trong 1/4 episode; biên
  dịch mặt nạ theo mean/CVaR/max của chi phí can thiệp qua các episode.

## Phát hiện chính (số exact từ `benchmarks/bench.py`, 8 bảng, ~95 giây)

1. **Vị trí quyết định gần như tất cả.** Drift giống hệt mọi block, cache một
   nửa (N=20): ρ=0,5 cache nửa đầu lỗi 0,000977 so nửa cuối 1,0 (hơn 1.000
   lần); ρ=0,8 là 0,107 so 1,0; ρ=1 vị trí vô nghĩa (đều 1,0); ρ=1,2 suffix
   khuếch đại nên tối ưu **đảo ngược** — cache nửa cuối (1,0 so 6,19). Oracle
   luôn là một đầu mút, không bao giờ ở giữa.
2. **Greedy nhân quả tối ưu tuyệt đối trong census drift cùng dấu; feature
   greedy không bao giờ tối ưu.** 30 instance/rho, 4×4, K=8: causal greedy
   khớp oracle **120/120** ở cả bốn ρ ∈ {0,5; 0,8; 0,9; 1,2} (swap refinement
   không còn gì để sửa); intervention greedy gần tối ưu (tỉ lệ lỗi TB
   1,000–1,005, tối ưu 20–29/30); feature greedy tỉ lệ lỗi TB **43,97** ở
   ρ=0,5, 2,18 ở ρ=0,8, 1,26 ở ρ=0,9, 1,72 ở ρ=1,2 — tối ưu **0/120**. Càng
   hấp thụ mạnh, mù vị trí càng đắt.
3. **Tương tác cặp: cùng dấu thì luôn siêu cộng, trái dấu thì hủy nhau.**
   Drift cùng dấu: tương tác `f({i,j})−f({i})−f({j})+f(∅) > 0` ở
   **2.400/2.400** cặp — cache hai block luôn tệ hơn tổng chi phí đơn lẻ vì
   mỗi block cache tước mất một lần hấp thụ của block kia. Drift có dấu:
   1.308 dương / 1.092 âm. Hệ quả: oracle trên drift có dấu khai thác hủy
   lỗi chính xác (lỗi danh nghĩa TB 0,0125) nhưng **giòn** — jitter drift
   ±10% thổi lỗi lên 0,0815 (×6,5), còn mặt nạ causal+swap dưới cùng jitter
   là 0,0728. Tối ưu cho một episode là tối ưu cho sự trùng hợp.
4. **Drift suy giảm theo bước khử nhiễu không cứu được feature greedy.** Drift
   bước t là `½·decay^t`, ρ=½: decay=0,8 oracle vẫn cache 9 block đầu tiên
   trong khi feature greedy (cache block drift nhỏ ở cuối) lỗi gấp **262
   lần**; decay=0,6 gấp 111 lần; chỉ khi decay=0,2 (drift cuối nhỏ hơn đầu
   625 lần) oracle mới rời đầu mút và tỉ lệ còn 4,66. Suy giảm suffix thắng
   suy giảm drift trong một khoảng rất rộng.
5. **Kinematics bất đẳng hướng phạt mù hướng.** Drift mọi block cùng chuẩn
   feature, xen kẽ hướng x/y, `J=diag(1,κ)`: κ=1 feature greedy tối ưu;
   κ=2 tỉ lệ lỗi 1,12; κ=4 là 1,48; κ=8 là 2,20; κ=16 là **3,23** và mặt nạ
   oracle cache toàn block hướng x. Độ giống feature không phân biệt được
   hai block mà Jacobian phân biệt gấp 16 lần.
6. **Biên dịch tail-risk cứu đúng chỗ mean mù.** Block nóng ở vị trí 0 (sớm,
   được suffix hấp thụ nên mean thấy rẻ): biên dịch theo mean cache nó
   6/12 lần, tỉ lệ lỗi đuôi 1,52; theo CVaR/max chỉ cache 3/12, tỉ lệ đuôi
   **1,31**. Block nóng ở cuối (vị trí 11) không bao giờ bị cache bởi bất kỳ
   tiêu chí nào — tail-risk không tốn gì ở đó. Số episode hiệu chuẩn
   2→40 cho tỉ lệ đuôi 1,19/1,17/1,15/1,08/1,18: phẳng, nhiễu chi phối —
   trong mô hình lab, thêm episode không mua thêm an toàn đuôi một cách hệ
   thống.
7. **Đường cong ngân sách dốc ở cuối.** Reuse 20% lỗi oracle 0,074; 40% là
   0,371; 60% là 1,399; 75% là 3,474; 90% là 8,138; 100% là 14,337 — mỗi
   20% reuse cuối đắt gấp nhiều lần 20% đầu, vì block bị ép cache dần tiến
   về cuối chuỗi nơi không còn suffix hấp thụ. Feature greedy ở cùng ngân
   sách lỗi gấp 4,9 lần (20% reuse) đến 1,6 lần (75%) so oracle; causal
   greedy trùng oracle mọi điểm.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~95 giây
```

## Giới hạn

Mô hình tuyến tính một trạng thái lỗi: không có phi tuyến của mạng khử nhiễu,
ρᵢ và dᵢ là tham số đặt tay chứ không đo từ policy thật, Jacobian hằng số,
mặt nạ đóng băng theo bước–lớp (không chọn online). Census "causal greedy tối
ưu 120/120" là quan sát trên drift cùng dấu trong mô hình này, chưa phải định
lý; drift có dấu phá vỡ nó ngay (mục 3). Hướng v0.2: đọc toàn văn đối chiếu
định nghĩa EE-Pose/tail-risk/pair refinement thật, ρ phụ thuộc trạng thái
(suffix phi tuyến), drift tương quan giữa các bước, ngân sách theo chi phí
tính toán không đều mỗi block, mặt nạ điều kiện theo quan sát.

## English summary

Exact small-model lab (stdlib Python, `Fraction` arithmetic) inspired by the
CausalCache abstract (arXiv:2612.36088; abstract only — the authors' system
and RoboTwin2 numbers are not reproduced). A diffusion policy's blocks either
recompute (scaling incoming error by rho: absorb if rho<1, amplify if rho>1)
or reuse a stale feature (injecting drift d_i); end-effector pose error is
||J x||^2 with an exhaustive mask oracle. Findings: cache position dominates
(identical drift, rho=0.5: caching the first half errs 0.000977 vs 1.0 for
the last half; rho>1 flips the optimum to the tail); sequential causal
greedy is oracle-optimal on 120/120 unsigned-drift instances while feature
greedy is optimal 0/120 (mean error ratio 44x at rho=0.5); pair interactions
are always superadditive for unsigned drifts (2400/2400) but signed drifts
let the oracle exploit exact cancellation that breaks under +-10% jitter
(0.0125 -> 0.0815); step-decaying drift still loses to suffix absorption
(feature greedy 262x worse at decay 0.8); Jacobian anisotropy kappa=16 makes
feature greedy 3.23x worse; tail-risk (CVaR/max) compilation halves how
often an early spiking block gets cached vs mean compilation (3/12 vs 6/12,
tail ratio 1.31 vs 1.52); calibration size 2-40 episodes is flat.
