# CarryMamba

从 Mamba 状态空间的特性出发设计的时序预测模型：状态不清零、预测起点处变量之间交换状态（时间滞后关系）、对“响应”做选择。

第一版代码，结构与自检已完成，完整基准结果和说明随后补充。

```bash
python tests/test_carrymamba.py                                        # 自检
python -m carrymamba.train --data ETTm1 --pred_len 96 --data_dir <数据目录>
```
