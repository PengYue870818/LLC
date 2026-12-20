# 出图出表说明

这个包里只有“从原始解生成图/表”的程序，**不会重新跑时间演化**。  
它读取已经算好的原始解目录（例如 `from_zero\`），生成 8 张图、表 1–4、§11.2、§11.5，并做 15 项论文数字核对。

## 一、包里的程序

| 文件 | 作用 |
|---|---|
| `run_all.py` | 总控，按 13 步依次出图/出表/核对 |
| `fig1_causal.py` … `fig8_mass.py` | 6 个出图脚本，共 8 张图 |
| `table_mf.py` … `lambda_scan.py` | 6 个出表/分析脚本 |
| `verify_paper.py` | 论文 15 个数字核对 |
| `Yue_Du.py` | 求解器 + 分析库（出图脚本要 import） |
| `core_numba.py` | numba 加速内核 |
| `requirements.txt` | Python 依赖 |
| `run_figures.bat` | Windows 一键脚本 |

## 二、前提

师兄已经用 `run_from_zero.bat` 或手动命令生成了原始解，目录类似：

```
from_zero\
  eqzoom_v2\
  scan_eps-1_v2\
  scan_eps0.5_v2\
  scan_eps2_v2\
  full_small_v2\
  full_small_v2_h005\
  zoom_base_h1e3_v2\
  ...
  h25_eps2\
```

`eqzoom_v2`、`scan_eps*`、`full_small*`、`zoom_*`、`h4_v5_x2`、`h25_*` 必须直接在这个目录下。

## 三、最简单：用 `run_figures.bat`

把 `run_figures.bat` 和本包放在一起，然后在 cmd 里：

```bat
run_figures.bat "from_zero"
```

它会：

1. 把 `DATA_ROOT` 指向你给的原始解目录；
2. 运行 `run_all.py`；
3. 结果写到本包的 `output\` 下；
4. 最后停住，按任意键关闭。

如果只想跑其中一步：

```bat
run_figures.bat "from_zero" --only fig8
```

如果 `python` 不是装好依赖的那个解释器，用记事本打开 `run_figures.bat`，把：

```bat
set "PY=python"
```

改成：

```bat
set "PY=python"
```

## 四、手动跑

在 cmd 里进入本包目录：

```bat
cd /d <本包目录>
set DATA_ROOT=from_zero
python run_all.py
```

如果原始解就在本包旁边（本包目录下直接能看到 `eqzoom_v2`），可以不设 `DATA_ROOT`，直接：

```bat
python run_all.py
```

注意：cmd 里的 `set DATA_ROOT=...` 只对当前窗口有效。

## 五、会输出什么

### 图（8 个 PDF + 8 个 PNG）

```
output\paper_fig1_causal_diagram.pdf/.png
output\paper_app_fig2_kasner.pdf/.png
output\paper_app_fig3_QK.pdf/.png
output\paper_app_fig4_scatter.pdf/.png
output\paper_app_fig5_hvseps.pdf/.png
output\paper_app_fig6_initial_data.pdf/.png
output\paper_app_fig7_constraints.pdf/.png
output\paper_app_fig8_mass.pdf/.png
```

### 表/分析日志

```
output\table_mf.log       表 1
output\table_main.log     表 2
output\main_table.json    表 2 的机器可读版
output\table_cm.log       表 3
output\regions.log        表 4 中段/下段
output\error_budget.log   第 11.2 节
output\lambda_scan.log    第 11.5 节
```

### 论文数字核对

```
output\verify.log
```

最后一行应为：

```
pass 15   fail 0   skip 0
```

## 六、预计时间与内存

- 全套 13 步：约 **20–25 分钟**；
- 最慢的是 `fig3_5` 和 `verify`；
- 峰值内存约 **3 GB**；
- 只跑 `fig6`、`fig8`、`table_mf`、`regions` 约 1 分钟。

## 七、只跑一部分

```bat
python run_all.py --only fig8
python run_all.py --only fig3_5 table_main verify
```

步骤名：

```
fig1  fig2  fig3_5  fig6  fig7  fig8
table_mf  table_main  table_cm  regions
error_budget  lambda_scan  verify
```

## 八、常见问题

1. **`skip ... missing run`**  
   `DATA_ROOT` 指错了，或者原始解不在同一层。检查 `DATA_ROOT\eqzoom_v2` 是否存在。

2. **`ModuleNotFoundError: No module named 'numpy'`**  
   用错 Python 了。把 `run_figures.bat` 里的 `set "PY=python"` 改成装好依赖的解释器完整路径。

3. **`MemoryError`**  
   关掉其他大程序，单独跑 `python run_all.py --only fig3_5`。

4. **`output` 里是旧图**  
   `run_all.py` 只覆盖本次跑到的同名文件，不清空目录；看时间戳。

5. **`verify` 有 FAIL**  
   打开 `output\verify.log`，每行会写“算出多少、论文多少、容差多少”。

6. **`python Yue_Du.py` 默认 FAIL**  
   那是 h=0.02 的粗自检，不是论文检查；出图出表只用 `run_all.py` / `verify_paper.py`。

## 九、一句话

```bat
run_figures.bat "你的 from_zero 路径"
```

或者：

```bat
set DATA_ROOT=你的 from_zero 路径
python run_all.py
```

跑完看 `output\`：8 张图 + 表 1–4 + §11.2/§11.5 + `verify.log`。
