# voc-batch-1 · v60 变体批量作业（开发队列）

5 个 v60 变体，只改原生前缀长度与有界答案上限，其余与 v60-signal 的 v60_512 分支相同：p64_c384、p64_c448、p32_c512、p128_c512、p64_c640（参照点 p64_c512 已在 v60-signal 测过）。队列与种子同 v60-signal。由 run_v60_batch.py 依 VARIANTS.json 依次跑完，每个变体×面板×批×种子一个文件，SHA-256 回执，可断点续跑（已存在且绑定一致的文件跳过，不一致的改名 .stale 后重算）。

- 本机结构测试：src/structural_test.py（假后端，无 torch）：smoke 每个变体 1 批共 5 份；全量 50 份；删 2 份、损坏 1 份后续跑只重算 3 份。本机与云端都没有 torch，也连不上 Hugging Face，真实模型的冒烟在 GPU 上由 start.sh 先做。
- 规模：按 v60-signal 的计时（生成部分 35 分钟），约 2.5–3 小时 GPU；输出很小。
- GPU：用调度程序传入的 CUDA_VISIBLE_DEVICES（默认 0），不写死卡号；权重 /workspace/voc/qwen3-0.6b，缺失时按固定版本下载并核对哈希。
- 评分：按 v60-signal/analysis/matrix/MATRIX_PLAN.md 的切分和选择规则，事先写定，不看结果再改。
- 批准范围：v60 方向、开发队列（用户 15:29 批准 GPU 运行；规则见 AGENTS.md「不停工规则」第 3 条）。

## 评分（事先写定）
analysis/score_batch1.py：和同硬件的 Original70（o70-5090/results/out）对比；参照 p64_c512 取自 v60-signal。切分沿用 MATRIX_PLAN（20% 留出）。合格条件：4 格节省都 ≥ 50% 且没有缺失；赢家取最差格最高的变体；留出集只评赢家和 p64_c512 各一次。已用假数据测试过：与参照相同的变体结果完全一致，节省不足的变体不合格。
用法：`PYTHONPATH=../../v60-signal/analysis python3 score_batch1.py --batch ../results/out --ref ../../v60-signal/results/out --o70 ../../o70-5090/results/out --out BATCH1_SCORES.json`
