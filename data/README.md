# 硬件实测 9 分类数据目录

采集服务会把硬件上传的样本保存到：

```text
data/hardware_9class_512.csv
```

每条样本对应硬件在 `100Hz` 采样下的一个 `512` 点窗口，约 `5.12` 秒。硬件只需要上传 9 个特征：

```json
{
  "max": 0.12,
  "min": -0.10,
  "mean": 0.01,
  "sd": 0.03,
  "rms": 0.04,
  "skewness": 0.15,
  "kurtosis": 3.20,
  "crest": 2.80,
  "form": 1.40
}
```

网页会负责给样本添加 `label`、`session_id`、`window_size`、`sampling_rate` 等字段。
