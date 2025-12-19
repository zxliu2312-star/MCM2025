第一题：

考虑到真是比赛时间有限，先用自顶向下建模。

直接从数据量少，考虑方面少的国家层面开始建模（综合评估影响力最大的因素应该是国力和主办地区因素）：

$ \mathrm{Medals}_{c,t}
= \alpha \cdot \mathrm{HistoricalStrength}_{c,t}
+ \beta \cdot \mathrm{Host}_{c,t}
+ \varepsilon_{c,t} $

其中HistoricalStrengthc可以简单计算为$ \mathrm{HistoricalStrength}_{c,t}
= \sum_{k=1}^{K} w_k \cdot \mathrm{TotalMedals}_{c,t-k} $

其中$ w_k $可以通过

$ \mathrm{TotalMedals}_{c,t}
= \alpha
+ \sum_{k=1}^{K} \beta_k \cdot \mathrm{TotalMedals}_{c,t-k}
+ \varepsilon_{c,t} $

$ w_k
= \frac{\beta_k}{\sum_{j=1}^{K} \beta_j} $



但是这样跑出来效果不是很好：  
![](https://cdn.nlark.com/yuque/0/2025/png/60500627/1765769184381-640e75eb-95bb-4563-b00f-d61dc1386c58.png)  
α (intercept): 0.6488011690561386

β coefficients: [0.38464664 0.26120583 0.27859938]

w_1 = 0.416

w_2 = 0.283

w_3 = 0.301

RMSE: 4.446105796020476

R²: 0.7124649337414635

可以发现对弱国的误差不算太大，但是对强国的预测有很多点偏的都有点多。考虑改基础模型或者进入下一层（项目层）来优化预测效果。

同时也对单一国家（强国做了第一层预测）：  
![](https://cdn.nlark.com/yuque/0/2025/png/60500627/1765778469131-69fe41e2-92dc-4ae5-8010-33768237e88f.png)  
因为是时间序列预测所以初期效果不理想，但是后期还不错  
  




## **加入项目层后关键建模如下**
历史实力（国家层）：

$ \mathrm{HistoricalStrength}_{c,t} = \sum_{k=1}^{K} w_k \cdot \mathrm{Gold}_{c,t-4k}, \quad w_k = \frac{e^{-k}}{\sum_{j=1}^{K} e^{-j}} $

国家层金牌预测：

$ \mathrm{Gold}_{c,t} = \alpha \cdot \mathrm{HistoricalStrength}_{c,t} + \beta \cdot \mathrm{Host}_{c,t} + \varepsilon_{c,t} $

项目层比例：

$ \mathrm{Share}_{c,s,t} = \frac{\sum_{k=1}^{K} e^{-k} \cdot \mathrm{Gold}_{c,s,t-4k}}{\sum_s \sum_{k=1}^{K} e^{-k} \cdot \mathrm{Gold}_{c,s,t-4k}} $

项目层预测金牌：

$ \hat{G}_{c,s,t} = \mathrm{Share}_{c,s,t} \cdot \mathrm{Gold}_{c,t} \cdot \frac{E_{s,t}}{\sum_s E_{s,t}} $





