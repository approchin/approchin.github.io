# 可复现的实验图

科研图源于已发布的 Bell 聚合结果与原版 Atlas 汇总。按铃主比较以场景对为单位。控制比较仅使用所有分组共同的 40 个场景。原版图谱的 Wilson 区间描述各任务目前已记录的随机场景。

```bash
python -m pip install -r figures/requirements.txt
python -B figures/plot_bell_outcomes.py
python -B figures/plot_bell_controls.py
python -B figures/plot_atlas.py
```

[按铃配对结果 PDF](output/bell-outcomes.pdf) · [共同场景对照 PDF](output/bell-controls.pdf) · [50 任务图谱 PDF](output/atlas-by-task.pdf)
