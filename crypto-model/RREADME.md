[
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"vol_20",
"dist_ema_50",
"ema_50_slope",
"rolling_dd_20",
],

    # 2) Trend-structure regime set
    [
        "ret_1",
        "ret_5",
        "vol_10",
        "dist_ema_50",
        "dist_ema_100",
        "dist_ema_200",
        "ema_50_200_spread",
        "adx_14",
    ],

    # 3) Mean-reversion / range regime set
    [
        "ret_1",
        "ret_5",
        "vol_10",
        "bb_percent_b",
        "price_z_20",
        "rolling_dd_20",
        "atr_norm_14",
    ],

    # 4) Volatility-regime set
    [
        "ret_1",
        "ret_5",
        "ret_20",
        "vol_5",
        "vol_10",
        "vol_20",
        "vol_ratio_5_20",
        "atr_norm_14",
        "downside_vol_20",
    ],

    # 5) Momentum acceleration set
    [
        "ret_1",
        "ret_3",
        "ret_5",
        "ret_10",
        "ret_20",
        "ema_20_slope",
        "ema_50_slope",
        "dist_ema_50",
    ],

    # 6) Downside-stress regime set
    [
        "ret_1",
        "ret_5",
        "vol_10",
        "downside_vol_10",
        "downside_vol_20",
        "rolling_dd_20",
        "rolling_dd_50",
        "dist_ema_200",
    ],

    # 7) Trend + volume confirmation
    [
        "ret_1",
        "ret_5",
        "ret_20",
        "vol_10",
        "dist_ema_50",
        "ema_50_200_spread",
        "adx_14",
        "volume_z_20",
        "obv_slope_20",
    ],

    # 8) Compact robust set
    [
        "ret_1",
        "ret_5",
        "ret_20",
        "vol_10",
        "dist_ema_50",
        "rolling_dd_20",
    ],

    ["ret_1","ret_5","ret_20","vol_10","vol_20","dist_ema_50","ema_50_slope","rolling_dd_20"],
    ["ret_1","ret_5","dist_ema_50","dist_ema_100","dist_ema_200","ema_50_200_spread","adx_14","aroon_osc_25"],
    ["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rsi_14","cci_20"],
    ["ret_1","ret_5","ret_20","vol_5","vol_10","vol_20","vol_ratio_5_20","atr_norm_14","choppiness_14"],
    ["ret_1","ret_5","vol_10","dist_ema_50","adx_14","ad_line_slope_20","chaikin_money_flow_20","twiggs_money_flow_21"],
    ["ret_1","ret_5","downside_vol_10","downside_vol_20","rolling_dd_20","rolling_dd_50","atr_norm_14","dist_ema_200"],
    ["ret_1","ret_5","ret_20","dist_ema_50","ema_50_200_spread","adx_14","volume_z_20","obv_slope_20"],
    ["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20"],

##best candidates to try
[
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"dist_ema_50",
"rolling_dd_20",
"bb_percent_b",
"atr_norm_14",
"adx_14",
"volume_z_20",
],
[
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"dist_ema_50",
"ema_50_200_spread",
"rolling_dd_20",
"bb_percent_b",
"adx_14",
"obv_slope_20",
], [
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"dist_ema_50",
"rolling_dd_20",
"bb_percent_b",
"atr_norm_14",
],
["ret_1","ret_5","vol_10","bb_percent_b","price_z_20","rolling_dd_20","atr_norm_14"],
["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rsi_14","cci_20"],
["ret_1","ret_3","ret_5","ret_10","ret_20","ema_20_slope","ema_50_slope","dist_ema_50"],
["ret_1","ret_5","ret_20","vol_10","vol_20","dist_ema_50","ema_50_slope","rolling_dd_20"],

=== BEST MODELS (BEST TEST GENERALIZATION) ===
token features feature_count n_states covariance_type train_rows test_rows train_score test_score score_gap train_aic ... train_switch_rate test_switch_rate train_avg_state_duration test_avg_state_duration equity_final total_return cagr max_drawdown sharpe position_map train_state_returns
8 BTC ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 152479.972852 42235.696302 110244.276550 -304561.945704 ... 0.075894 0.070170 13.176344 14.251163 1256.667519 0.256668 0.177384 -0.155954 0.904266 {3: 0.0, 2: 0.0, 0: 0.5, 4: 1.0, 1: 1.0} {3: -0.0004456701349866, 2: 0.0007398835585175...
128 XRP ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 156581.868920 39935.791878 116646.077043 -312765.737840 ... 0.074434 0.067974 13.434687 14.711538 8719.182414 7.719182 3.710702 -0.278003 2.905242 {2: 0.0, 3: 0.3333333333333333, 4: 0.666666666... {2: -0.0019818938151855577, 3: -0.000512259711...
80 ETH ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 150910.946686 39159.210401 111751.736285 -301423.893371 ... 0.059400 0.066667 16.834938 15.000000 3127.544077 2.127544 1.261571 -0.398133 2.030881 {1: 0.0, 4: 0.0, 2: 0.5, 3: 1.0, 0: 1.0} {1: -0.005290684062439343, 4: -7.6417561449070...
32 BTC ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 136076.216305 38785.113710 97291.102594 -271754.432609 ... 0.039137 0.015359 25.551148 65.106383 1117.720300 0.117720 0.082908 -0.209503 0.517376 {1: 0.0, 2: 0.3333333333333333, 4: 0.666666666... {1: -0.000641068173585381, 2: 6.27362316418001...
56 ETH ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 142218.910644 38210.731787 104008.178857 -284039.821289 ... 0.077444 0.093016 12.912540 10.750877 3070.367845 2.070368 1.229566 -0.122469 3.483112 {0: 0.0, 4: 0.0, 1: 0.5, 3: 1.0, 2: 1.0} {0: -0.0016096797259376344, 4: 8.8367151773215...
104 XRP ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 142081.041827 36741.470916 105339.570911 -283764.083655 ... 0.218786 0.208877 4.570683 4.787500 13030.925603 12.030926 5.265140 -0.153567 4.911984 {3: 0.0, 4: 0.0, 2: 0.5, 1: 1.0, 0: 1.0} {3: -0.002004911133672504, 4: -0.0003059003883...
14 BTC ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 42423.221990 18219.306743 24203.915248 -84358.443981 ... 0.143230 0.141645 6.981766 7.059908 1418.660716 0.418661 0.283972 -0.218733 1.080211 {3: 0.0, 4: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {3: -5.8797437204029056e-05, 4: -2.71095846455...
2 BTC ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 28496.564355 14208.470831 14288.093524 -56505.128710 ... 0.124541 0.127937 8.029489 7.816327 1616.832437 0.616832 0.409755 -0.149160 1.485896 {1: 0.0, 0: 0.0, 2: 0.5, 3: 1.0, 4: 1.0} {1: -0.00024822961844290755, 0: -4.86907463431...
26 BTC ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 28496.564354 14208.470802 14288.093552 -56505.128709 ... 0.124541 0.127937 8.029489 7.816327 1616.832437 0.616832 0.409755 -0.149160 1.485896 {1: 0.0, 0: 0.0, 2: 0.5, 3: 1.0, 4: 1.0} {1: -0.00024822961844290755, 0: -4.86907463431...
62 ETH ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 36151.417876 11319.159528 24832.258348 -71814.835752 ... 0.123562 0.138381 8.093131 7.226415 1722.020539 0.722021 0.474718 -0.382494 1.155447 {4: 0.0, 3: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {4: -0.0004715094192093912, 3: -0.000169567001...

[10 rows x 23 columns]

=== POSSIBLE OVERFITTED MODELS ===
token features feature_count n_states covariance_type train_rows test_rows train_score test_score score_gap train_aic ... train_switch_rate test_switch_rate train_avg_state_duration test_avg_state_duration equity_final total_return cagr max_drawdown sharpe position_map train_state_returns
128 XRP ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 156581.868920 39935.791878 116646.077043 -312765.737840 ... 0.074434 0.067974 13.434687 14.711538 8719.182414 7.719182 3.710702 -0.278003 2.905242 {2: 0.0, 3: 0.3333333333333333, 4: 0.666666666... {2: -0.0019818938151855577, 3: -0.000512259711...
80 ETH ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 150910.946686 39159.210401 111751.736285 -301423.893371 ... 0.059400 0.066667 16.834938 15.000000 3127.544077 2.127544 1.261571 -0.398133 2.030881 {1: 0.0, 4: 0.0, 2: 0.5, 3: 1.0, 0: 1.0} {1: -0.005290684062439343, 4: -7.6417561449070...
8 BTC ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 152479.972852 42235.696302 110244.276550 -304561.945704 ... 0.075894 0.070170 13.176344 14.251163 1256.667519 0.256668 0.177384 -0.155954 0.904266 {3: 0.0, 2: 0.0, 0: 0.5, 4: 1.0, 1: 1.0} {3: -0.0004456701349866, 2: 0.0007398835585175...
104 XRP ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 142081.041827 36741.470916 105339.570911 -283764.083655 ... 0.218786 0.208877 4.570683 4.787500 13030.925603 12.030926 5.265140 -0.153567 4.911984 {3: 0.0, 4: 0.0, 2: 0.5, 1: 1.0, 0: 1.0} {3: -0.002004911133672504, 4: -0.0003059003883...
56 ETH ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 142218.910644 38210.731787 104008.178857 -284039.821289 ... 0.077444 0.093016 12.912540 10.750877 3070.367845 2.070368 1.229566 -0.122469 3.483112 {0: 0.0, 4: 0.0, 1: 0.5, 3: 1.0, 2: 1.0} {0: -0.0016096797259376344, 4: 8.8367151773215...
32 BTC ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 136076.216305 38785.113710 97291.102594 -271754.432609 ... 0.039137 0.015359 25.551148 65.106383 1117.720300 0.117720 0.082908 -0.209503 0.517376 {1: 0.0, 2: 0.3333333333333333, 4: 0.666666666... {1: -0.000641068173585381, 2: 6.27362316418001...
110 XRP ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 55143.399206 2873.479010 52269.920196 -109798.798413 ... 0.140537 0.167428 7.115563 5.972710 6844.862680 5.844863 2.954382 -0.295561 2.334632 {3: 0.0, 4: 0.0, 0: 0.5, 1: 1.0, 2: 1.0} {3: -0.0003608593271528753, 4: -0.000136699240...
98 XRP ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 37787.669964 3330.959651 34456.710313 -75087.339928 ... 0.097690 0.106070 10.236424 9.427692 4601.066173 3.601066 1.977004 -0.293233 2.041334 {0: 0.0, 2: 0.0, 4: 0.5, 1: 1.0, 3: 1.0} {0: -0.00036334073354484816, 2: -0.00030097483...
122 XRP ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 37787.669959 3330.960039 34456.709920 -75087.339919 ... 0.097690 0.106070 10.236424 9.427692 4601.066173 3.601066 1.977004 -0.293233 2.041334 {0: 0.0, 2: 0.0, 4: 0.5, 1: 1.0, 3: 1.0} {0: -0.00036334073354484816, 2: -0.00030097483...
62 ETH ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 36151.417876 11319.159528 24832.258348 -71814.835752 ... 0.123562 0.138381 8.093131 7.226415 1722.020539 0.722021 0.474718 -0.382494 1.155447 {4: 0.0, 3: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {4: -0.0004715094192093912, 3: -0.000169567001...
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
g. Current: 37514.08496992561 is not greater than 37514.08503006483. Delta is -6.013922393321991e-05
Model is not converging. Current: 37433.351985496876 is not greater than 37433.355353046056. Delta is -0.0033675491795293055
✅ XRP | states=5 | cov=full | feat=8 | test_score=3330.96 | CAGR=197.70% | MDD=-29.32% | Sharpe=2.04

=== BEST MODELS (BEST TEST GENERALIZATION) ===
token features feature_count n_states covariance_type train_rows test_rows train_score test_score score_gap train_aic ... train_switch_rate test_switch_rate train_avg_state_duration test_avg_state_duration equity_final total_return cagr max_drawdown sharpe position_map train_state_returns
11 BTC ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 154523.673516 42613.336678 111910.336838 -308649.347032 ... 0.068304 0.069843 14.640382 14.317757 1476.373185 0.476373 0.321093 -0.198306 1.135126 {1: 0.0, 4: 0.0, 2: 0.5, 3: 1.0, 0: 1.0} {1: -0.00021928104986142672, 4: 2.498868845210...
32 ETH ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 157690.968027 40674.939380 117016.028648 -314983.936055 ... 0.075159 0.083225 13.305103 12.015686 3173.733877 2.173734 1.282961 -0.314686 2.584083 {2: 0.0, 4: 0.0, 3: 0.5, 1: 1.0, 0: 1.0} {2: -0.00047272342347847666, 4: -0.00043197142...
53 XRP ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 154432.592590 39084.596918 115347.995672 -308467.185180 ... 0.010772 0.013381 92.833333 74.731707 2003.746197 1.003746 0.643398 -0.174454 1.824059 {0: 0.0, 2: 0.5, 4: 1.0} {0: -5.038207344902654e-05, 2: 0.0021920007470...
35 ETH ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 150759.839383 38852.430055 111907.409328 -301121.678766 ... 0.353460 0.373203 2.829172 2.679510 2061.018660 1.061019 0.677970 -0.364390 1.394262 {3: 0.0, 2: 0.0, 4: 0.5, 1: 1.0, 0: 1.0} {3: -0.0042146868869956935, 2: -0.000530633983...
56 XRP ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 150793.789113 38197.828872 112595.960241 -301189.578226 ... 0.028842 0.030392 34.671388 32.903226 2354.019664 1.354020 0.845438 -0.149354 2.539162 {1: 0.0, 4: 0.3333333333333333, 3: 0.666666666... {1: -0.00026285181153268554, 4: 0.001100268563...
14 BTC ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 127650.189888 37016.125848 90634.064040 -254902.379776 ... 0.020427 0.006863 48.956000 145.714286 1168.096901 0.168097 0.117619 -0.212872 0.581360 {3: 0.0, 4: 0.0, 1: 0.5, 2: 1.0, 0: 1.0} {3: -0.004628268326395127, 4: -0.0036046498539...
17 BTC ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 42423.221989 18219.306719 24203.915271 -84358.443978 ... 0.143230 0.141645 6.981766 7.059908 1418.660716 0.418661 0.283972 -0.218733 1.080211 {3: 0.0, 4: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {3: -5.8797437204029056e-05, 4: -2.71095846455...
20 BTC ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 28496.564355 14208.470801 14288.093554 -56505.128710 ... 0.124541 0.127937 8.029489 7.816327 1616.832437 0.616832 0.409755 -0.149160 1.485896 {1: 0.0, 0: 0.0, 2: 0.5, 3: 1.0, 4: 1.0} {1: -0.00024822961844290755, 0: -4.86907463431...
38 ETH ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 36151.417877 11319.159544 24832.258333 -71814.835754 ... 0.123562 0.138381 8.093131 7.226415 1722.020539 0.722021 0.474718 -0.382494 1.155447 {4: 0.0, 3: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {4: -0.0004715094192093912, 3: -0.000169567001...
41 ETH ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 24006.995160 7855.655483 16151.339677 -47525.990320 ... 0.111483 0.126958 8.969985 7.876607 2041.564148 1.041564 0.665508 -0.289950 1.461862 {3: 0.0, 2: 0.0, 0: 0.5, 1: 1.0, 4: 1.0} {3: -0.00038154479451814506, 2: -5.71662054839...

[10 rows x 23 columns]

=== POSSIBLE OVERFITTED MODELS ===
token features feature_count n_states covariance_type train_rows test_rows train_score test_score score_gap train_aic ... train_switch_rate test_switch_rate train_avg_state_duration test_avg_state_duration equity_final total_return cagr max_drawdown sharpe position_map train_state_returns
32 ETH ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 157690.968027 40674.939380 117016.028648 -314983.936055 ... 0.075159 0.083225 13.305103 12.015686 3173.733877 2.173734 1.282961 -0.314686 2.584083 {2: 0.0, 4: 0.0, 3: 0.5, 1: 1.0, 0: 1.0} {2: -0.00047272342347847666, 4: -0.00043197142...
53 XRP ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 154432.592590 39084.596918 115347.995672 -308467.185180 ... 0.010772 0.013381 92.833333 74.731707 2003.746197 1.003746 0.643398 -0.174454 1.824059 {0: 0.0, 2: 0.5, 4: 1.0} {0: -5.038207344902654e-05, 2: 0.0021920007470...
56 XRP ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 150793.789113 38197.828872 112595.960241 -301189.578226 ... 0.028842 0.030392 34.671388 32.903226 2354.019664 1.354020 0.845438 -0.149354 2.539162 {1: 0.0, 4: 0.3333333333333333, 3: 0.666666666... {1: -0.00026285181153268554, 4: 0.001100268563...
11 BTC ret_1,ret_5,vol_10,bb_percent_b,price_z_20,rol... 7 5 full 12254 3064 154523.673516 42613.336678 111910.336838 -308649.347032 ... 0.068304 0.069843 14.640382 14.317757 1476.373185 0.476373 0.321093 -0.198306 1.135126 {1: 0.0, 4: 0.0, 2: 0.5, 3: 1.0, 0: 1.0} {1: -0.00021928104986142672, 4: 2.498868845210...
35 ETH ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 150759.839383 38852.430055 111907.409328 -301121.678766 ... 0.353460 0.373203 2.829172 2.679510 2061.018660 1.061019 0.677970 -0.364390 1.394262 {3: 0.0, 2: 0.0, 4: 0.5, 1: 1.0, 0: 1.0} {3: -0.0042146868869956935, 2: -0.000530633983...
14 BTC ret_1,ret_5,bb_percent_b,bb_bandwidth_20,price... 7 5 full 12239 3060 127650.189888 37016.125848 90634.064040 -254902.379776 ... 0.020427 0.006863 48.956000 145.714286 1168.096901 0.168097 0.117619 -0.212872 0.581360 {3: 0.0, 4: 0.0, 1: 0.5, 2: 1.0, 0: 1.0} {3: -0.004628268326395127, 4: -0.0036046498539...
59 XRP ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 55143.399196 2873.479304 52269.919892 -109798.798393 ... 0.140537 0.167428 7.115563 5.972710 6844.862680 5.844863 2.954382 -0.295561 2.334632 {3: 0.0, 4: 0.0, 0: 0.5, 1: 1.0, 2: 1.0} {3: -0.0003608593271528753, 4: -0.000136699240...
62 XRP ret_1,ret_5,ret_20,vol_10,vol_20,dist_ema_50,e... 8 5 full 12253 3064 37787.669965 3330.959649 34456.710315 -75087.339929 ... 0.097690 0.106070 10.236424 9.427692 4601.066173 3.601066 1.977004 -0.293233 2.041334 {0: 0.0, 2: 0.0, 4: 0.5, 1: 1.0, 3: 1.0} {0: -0.00036334073354484816, 2: -0.00030097483...
38 ETH ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 36151.417877 11319.159544 24832.258333 -71814.835754 ... 0.123562 0.138381 8.093131 7.226415 1722.020539 0.722021 0.474718 -0.382494 1.155447 {4: 0.0, 3: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {4: -0.0004715094192093912, 3: -0.000169567001...
17 BTC ret_1,ret_3,ret_5,ret_10,ret_20,ema_20_slope,e... 8 5 full 12253 3064 42423.221989 18219.306719 24203.915271 -84358.443978 ... 0.143230 0.141645 6.981766 7.059908 1418.660716 0.418661 0.283972 -0.218733 1.080211 {3: 0.0, 4: 0.0, 0: 0.5, 2: 1.0, 1: 1.0} {3: -5.8797437204029056e-05, 4: -2.71095846455...

[
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"dist_ema_50",
"rolling_dd_20",
"bb_percent_b",
"atr_norm_14",
],
##btc
["ret_1","ret_5","vol_10","bb_percent_b","price_z_20","rolling_dd_20","atr_norm_14"],
##eth
[
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"dist_ema_50",
"ema_50_200_spread",
"rolling_dd_20",
"bb_percent_b",
"adx_14",
"obv_slope_20",
],
##xrp
["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rsi_14","cci_20"],
[
"ret_1",
"ret_5",
"ret_20",
"vol_10",
"bb_percent_b",
"bb_bandwidth_20",
"price_z_20",
"rolling_dd_20",
"atr_norm_14",
"dist_ema_50",
"rsi_14",
],
["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20"],
["ret_1","ret_5","vol_10","bb_percent_b","price_z_20","rolling_dd_20","atr_norm_14"],
["ret_1","ret_5","vol_10","bb_percent_b","price_z_20","rolling_dd_20","dist_ema_50"],
["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rolling_dd_20","atr_norm_14"],
["ret_1","ret_5","ret_20","bb_percent_b","price_z_20","rolling_dd_20","dist_ema_50"],
["ret_1","ret_5","ret_20","vol_10","bb_percent_b","price_z_20","rolling_dd_20"],
["ret_1","ret_5","bb_percent_b","price_z_20","rolling_dd_20","atr_norm_14","rsi_14"]
] 08840597. Delta is -49364.59284064047
Model is not converging. Current: 71792.6191647206 is not greater than 129779.88066913348. Delta is -57987.261504412876
Model is not converging. Current: 107070.88792300192 is not greater than 150327.28011689184. Delta is -43256.392193889915
Model is not converging. Current: 145780.7739626106 is not greater than 145960.77178162843. Delta is -179.99781901782262
Model is not converging. Current: 27341.57473481345 is not greater than 153286.45682572803. Delta is -125944.88209091459
Model is not converging. Current: 33187.84432355096 is not greater than 138392.2301781694. Delta is -105204.38585461845
Model is not converging. Current: 129702.10764466776 is not greater than 146522.5390234265. Delta is -16820.431378758745
Model is not converging. Current: 71346.8624518306 is not greater than 143478.4241571944. Delta is -72131.56170536378
Model is not converging. Current: 37003.43267113251 is not greater than 124951.46523427787. Delta is -87948.03256314536
✅ XRP | states=5 | cov=full | feat=7 | test_score=38114.04 | CAGR=99.88% | MDD=-52.52% | Sharpe=1.30
✅ XRP | states=3 | cov=diag | feat=7 | test_score=-19212.89 | CAGR=137.23% | MDD=-43.55% | Sharpe=1.58
✅ XRP | states=5 | cov=diag | feat=7 | test_score=-15229.31 | CAGR=362.07% | MDD=-32.37% | Sharpe=2.50
Model is not converging. Current: 115600.18076667015 is not greater than 132976.96555778882. Delta is -17376.78479111867
Model is not converging. Current: 123857.4991285049 is not greater than 156075.4867144993. Delta is -32217.9875859944
Model is not converging. Current: 31529.586341244198 is not greater than 107019.15763033833. Delta is -75489.57128909414
Model is not converging. Current: 89883.23460642638 is not greater than 132181.53538323083. Delta is -42298.30077680445
Model is not converging. Current: 112264.71504131496 is not greater than 145202.29483684927. Delta is -32937.5797955343
Model is not converging. Current: 89981.9605799051 is not greater than 151499.28917021368. Delta is -61517.32859030858
Model is not converging. Current: 98593.21453127264 is not greater than 108318.08547051006. Delta is -9724.87093923743
Model is not converging. Current: 88222.15473706825 is not greater than 131442.40009164682. Delta is -43220.24535457857
Model is not converging. Current: 118422.77978478886 is not greater than 118813.45104625044. Delta is -390.6712614615826
Model is not converging. Current: 114451.51876615227 is not greater than 135796.20655178023. Delta is -21344.68778562796
✅ XRP | states=5 | cov=full | feat=7 | test_score=38521.13 | CAGR=178.64% | MDD=-16.00% | Sharpe=2.70

=== BEST MODELS (BEST TEST GENERALIZATION) ===
token ... train_state_returns
5 BTC ... {4: -0.0007798765565498631, 3: -0.000246600025...
26 BTC ... {3: -0.00584922120177922, 2: 0.000266036530209...
23 BTC ... {4: -0.00024386911103591909, 0: 4.215478807420...
80 XRP ... {2: -0.002258201946107886, 4: -0.0013265350278...
29 BTC ... {3: -0.0004977011332033297, 0: -0.000369316924...
20 BTC ... {1: -0.002162272622372858, 4: -0.0001449012164...
71 XRP ... {3: -0.003306201983165193, 4: -0.0008317250072...
11 BTC ... {0: -0.0006561189942757356, 1: -0.000551900220...
32 BTC ... {2: -5.745076645448328e-06, 1: 0.0001149670423...
92 XRP ... {4: -0.0011876686944616414, 1: -0.001100535174...

[10 rows x 23 columns]

=== POSSIBLE OVERFITTED MODELS ===
token ... train_state_returns
80 XRP ... {2: -0.002258201946107886, 4: -0.0013265350278...
71 XRP ... {3: -0.003306201983165193, 4: -0.0008317250072...
92 XRP ... {4: -0.0011876686944616414, 1: -0.001100535174...
98 XRP ... {2: -0.00016266311891515876, 3: 6.174031731001...
89 XRP ... {2: -0.00023016104900772482, 1: 0.000255722134...
53 ETH ... {0: -0.021363040629095664, 4: -0.0010551403785...
95 XRP ... {1: -0.0011782417286904676, 4: -0.000498694358...
44 ETH ... {1: -0.002538256053722716, 4: -0.0001659053596...
5 BTC ... {4: -0.0007798765565498631, 3: -0.000246600025...
86 XRP ... {3: -0.002694669315306839, 4: -0.0007067785563...

[10 rows x 23 columns]

✅ Excel saved: hmm_top_models_20260414_234020.xlsx

=== TOP 10 OVERALL ===
token feature_count n_states covariance_type test_score cagr max_drawdown sharpe quality_score
XRP 6 5 diag -12191.152817 6.117290 -0.274090 3.124924 0.736264
XRP 8 5 full -10731.554215 4.818375 -0.378418 2.914720 0.660197
XRP 8 5 diag -16247.321809 5.106867 -0.287402 2.893508 0.651730
XRP 7 5 diag -15871.310960 4.943031 -0.298990 2.927865 0.634751
XRP 7 5 diag -15093.642685 4.766991 -0.280884 2.855472 0.619806
XRP 11 5 full 41140.239137 3.406335 -0.270874 2.590755 0.604672
XRP 7 5 full 40715.979525 3.160144 -0.267434 2.445280 0.591073
XRP 7 5 full 39552.304492 3.053722 -0.389386 2.221839 0.587463
XRP 7 5 diag -15148.644159 4.264233 -0.260642 2.690605 0.581886
XRP 10 5 diag -13132.967188 3.850507 -0.297604 2.561698 0.566945
PS C:\Users\Admin\Desktop\shortt-term-tradingv1\crypto-model>

---

##xrp
["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rsi_14","cci_20"],
["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20"],
["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20","bb_percent_b","atr_norm_14"],
["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rolling_dd_20","atr_norm_14"],

# G1 (trend-enhanced)

["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20","bb_percent_b","atr_norm_14","adx_14"],

# G2 (volume-enhanced)

["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20","bb_percent_b","atr_norm_14","volume_z_20"],

# G3 (full hybrid - strongest candidate)

["ret_1","ret_5","ret_20","vol_10","dist_ema_50","rolling_dd_20","bb_percent_b","atr_norm_14","adx_14","volume_z_20"],

# B1 (trend-filtered MR)

["ret_1","ret_5","vol_10","bb_percent_b","price_z_20","rolling_dd_20","atr_norm_14","dist_ema_50"],

# B2 (MR + momentum)

["ret_1","ret_5","ret_20","vol_10","bb_percent_b","price_z_20","rolling_dd_20","atr_norm_14"],

# E1 (clean trend model)

["ret_1","ret_5","ret_20","vol_10","dist_ema_50","ema_50_200_spread","adx_14","obv_slope_20"],

# E2 (trend + vol)

["ret_1","ret_5","ret_20","vol_10","dist_ema_50","ema_50_200_spread","adx_14","obv_slope_20","atr_norm_14"],

# X1 (safer squeeze)

["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rsi_14","cci_20","atr_norm_14"],

# X2 (best balance)

["ret_1","ret_5","bb_percent_b","bb_bandwidth_20","price_z_20","rsi_14","cci_20","atr_norm_14","dist_ema_50"]
]
✅ XRP | states=5 | cov=full | feat=9 | test_score=37641.62 | CAGR=126.15% | MDD=-29.15% | Sharpe=1.79

=== BEST MODELS (BEST TEST GENERALIZATION) ===
token ... train_state_returns
11 BTC ... {0: -0.00605723472190551, 2: -0.00028496387804...
26 BTC ... {4: -0.0005076524614798517, 3: 0.0001601489925...
23 BTC ... {1: -0.0022188665736710966, 4: -0.000497452686...
35 BTC ... {0: -0.005527009202324331, 3: -0.0020089695552...
89 XRP ... {3: -6.682279193226895e-05, 4: 0.0005619711106...
80 XRP ... {3: -0.001161782615765799, 0: -5.5712742797408...
104 XRP ... {0: -0.004683434518647056, 4: -0.0014332230918...
38 BTC ... {2: -0.00021530108418645082, 0: -0.00013495253...
101 XRP ... {4: -0.0012948366573466027, 3: 6.6648806430861...
116 XRP ... {2: -0.0041677610566050035, 1: 0.0001158572458...

[10 rows x 23 columns]

=== POSSIBLE OVERFITTED MODELS ===
token ... train_state_returns
104 XRP ... {0: -0.004683434518647056, 4: -0.0014332230918...
89 XRP ... {3: -6.682279193226895e-05, 4: 0.0005619711106...
101 XRP ... {4: -0.0012948366573466027, 3: 6.6648806430861...
80 XRP ... {3: -0.001161782615765799, 0: -5.5712742797408...
116 XRP ... {2: -0.0041677610566050035, 1: 0.0001158572458...
11 BTC ... {0: -0.00605723472190551, 2: -0.00028496387804...
113 XRP ... {0: -0.0025209442711375814, 2: 0.0001376244597...
50 ETH ... {1: -0.007163233422974473, 4: -0.0013730296776...
35 BTC ... {0: -0.005527009202324331, 3: -0.0020089695552...
62 ETH ... {3: -0.004240918567310244, 1: -0.0015023359875...

[10 rows x 23 columns]

✅ Excel saved: hmm_top_models_20260415_001727.xlsx

=== TOP 10 OVERALL ===
token feature_count n_states covariance_type test_score cagr max_drawdown sharpe quality_score
XRP 9 5 full -14874.080439 6.425582 -0.218159 3.438905 0.711622
XRP 10 5 full -18198.161339 6.364840 -0.218159 3.457432 0.704905
XRP 6 5 diag -12191.152817 6.117290 -0.274090 3.124924 0.688449
XRP 8 5 full -10731.554215 4.818375 -0.378418 2.914720 0.625416
XRP 7 5 full 39352.256611 4.293657 -0.205488 3.794558 0.614949
XRP 9 5 diag -20516.928774 5.267852 -0.285478 2.931852 0.611148
XRP 8 5 diag -16247.321809 5.106867 -0.287402 2.893508 0.605533
XRP 8 5 diag -7496.216042 4.602837 -0.294405 2.835584 0.603207
XRP 10 5 diag -24695.140762 4.797949 -0.287402 2.833647 0.570535
XRP 8 5 diag -17175.179914 4.687608 -0.264173 2.764120 0.563186

top 3 best ,[
"ret_1","ret_5","ret_20","vol_10",
"bb_percent_b","price_z_20",
"rolling_dd_20","atr_norm_14",
"dist_ema_50"
],
[
"ret_1","ret_5","ret_20","vol_10",
"dist_ema_50","ema_50_200_spread",
"adx_14","obv_slope_20","atr_norm_14"
],[
"ret_1","ret_5",
"bb_percent_b","bb_bandwidth_20",
"price_z_20","rsi_14","cci_20",
"atr_norm_14","dist_ema_50"
]

feature_sets = [
[
"ret_1","ret_5","ret_20","vol_10",
"bb_percent_b","price_z_20",
"rolling_dd_20","atr_norm_14",
"dist_ema_50"
],
[
"ret_1","ret_5","ret_20","vol_10",
"dist_ema_50","ema_50_200_spread",
"adx_14","obv_slope_20","atr_norm_14"
],
[
"ret_1","ret_5",
"bb_percent_b","bb_bandwidth_20",
"price_z_20","rsi_14","cci_20",
"atr_norm_14","dist_ema_50"
],
[
"ret_1","ret_5","ret_20","vol_10",
"dist_ema_50","rolling_dd_20",
"bb_percent_b","atr_norm_14",
"adx_14","volume_z_20"
]
]

H2_unseen | FS4b | s5_full | Sharpe=1.67 | xsRet=+4.31% | trades=32
[ 400/400] PERMUTATION | p-value | FS4b | s5_full | real=1.67 vs random=-1.67 | p=0.000 \*\*\*

======================================================================
SCORECARD (with 0.1% transaction costs)
======================================================================

FS4 (200 tests) — BP: 0.735
Sharpe : med=1.52 worst=-2.29 best=4.93 std=1.40
Sharpe>0: 85% | Sharpe>0.5: 79%
CAGR>0 : 83% | median CAGR: 69.31%
MDD : median=-18.59% worst=-45.58%
BEATS BUY-HOLD: 72% of tests | median excess: 18.20%

FS4b (200 tests) — BP: 0.734
Sharpe : med=1.53 worst=-2.80 best=6.03 std=1.37
Sharpe>0: 86% | Sharpe>0.5: 76%
CAGR>0 : 84% | median CAGR: 74.17%
MDD : median=-21.79% worst=-47.10%
BEATS BUY-HOLD: 74% of tests | median excess: 15.63%

======================================================================
TRUE HOLD-OUT: 2025-H2 (never seen during feature selection)
======================================================================
FS4 | diag | BTC | Sharpe=-0.91 | CAGR=-15.14% | MDD=-16.45% | trades=159 | vs BH: +10.29% (YES)
FS4 | full | BTC | Sharpe=-0.33 | CAGR=-9.44% | MDD=-14.68% | trades=75 | vs BH: +13.36% (YES)
FS4 | diag | ETH | Sharpe=1.39 | CAGR=66.75% | MDD=-26.06% | trades=86 | vs BH: +9.84% (YES)
FS4 | full | ETH | Sharpe=3.54 | CAGR=273.04% | MDD=-13.07% | trades=67 | vs BH: +74.63% (YES)
FS4 | diag | XRP | Sharpe=2.28 | CAGR=140.36% | MDD=-17.48% | trades=100 | vs BH: +73.25% (YES)
FS4 | full | XRP | Sharpe=1.25 | CAGR=46.29% | MDD=-24.37% | trades=64 | vs BH: +38.80% (YES)
FS4 | diag | SOL | Sharpe=0.42 | CAGR=9.30% | MDD=-24.49% | trades=101 | vs BH: +23.61% (YES)
FS4 | full | SOL | Sharpe=0.91 | CAGR=33.28% | MDD=-25.75% | trades=87 | vs BH: +34.61% (YES)
FS4 | diag | BNB | Sharpe=1.90 | CAGR=86.20% | MDD=-21.00% | trades=76 | vs BH: +5.00% (YES)
FS4 | full | BNB | Sharpe=1.73 | CAGR=103.09% | MDD=-24.69% | trades=58 | vs BH: +11.13% (YES)
FS4b | diag | BTC | Sharpe=-1.42 | CAGR=-30.39% | MDD=-24.10% | trades=86 | vs BH: +1.54% (YES)
FS4b | full | BTC | Sharpe=-0.21 | CAGR=-5.09% | MDD=-14.18% | trades=62 | vs BH: +15.64% (YES)
FS4b | diag | ETH | Sharpe=1.54 | CAGR=75.71% | MDD=-28.43% | trades=75 | vs BH: +13.30% (YES)
FS4b | full | ETH | Sharpe=1.77 | CAGR=107.38% | MDD=-24.30% | trades=63 | vs BH: +24.88% (YES)
FS4b | diag | XRP | Sharpe=2.11 | CAGR=104.84% | MDD=-14.86% | trades=95 | vs BH: +61.20% (YES)
FS4b | full | XRP | Sharpe=1.69 | CAGR=98.37% | MDD=-25.16% | trades=52 | vs BH: +58.90% (YES)
FS4b | diag | SOL | Sharpe=0.57 | CAGR=16.47% | MDD=-26.10% | trades=79 | vs BH: +27.01% (YES)
FS4b | full | SOL | Sharpe=1.20 | CAGR=47.62% | MDD=-17.18% | trades=47 | vs BH: +40.72% (YES)
FS4b | diag | BNB | Sharpe=1.78 | CAGR=80.28% | MDD=-23.56% | trades=77 | vs BH: +2.80% (YES)
FS4b | full | BNB | Sharpe=1.67 | CAGR=84.34% | MDD=-25.65% | trades=32 | vs BH: +4.31% (YES)

--- Hold-out summary ---
med_sharpe pct_positive med_excess pct_beats_bh worst_mdd
feature_set  
FS4 1.320 80.0 0.185 100.0 -0.261
FS4b 1.608 80.0 0.203 100.0 -0.284

======================================================================
PERMUTATION TEST (is signal real or random?)
50 random shuffles per test. p < 0.05 = real signal.
======================================================================
FS4 | diag | BTC | real=-0.91 random=-5.08 (+/-1.09) p=0.000 REAL **_
FS4 | full | BTC | real=-0.33 random=-5.04 (+/-0.99) p=0.000 REAL _**
FS4b | diag | BTC | real=-1.42 random=-5.31 (+/-0.99) p=0.000 REAL **_
FS4b | full | BTC | real=-0.21 random=-4.91 (+/-0.90) p=0.000 REAL _**
FS4 | diag | ETH | real=1.39 random=-1.80 (+/-0.90) p=0.000 REAL **_
FS4 | full | ETH | real=3.54 random=-2.02 (+/-1.06) p=0.000 REAL _**
FS4b | diag | ETH | real=1.54 random=-1.78 (+/-0.92) p=0.000 REAL **_
FS4b | full | ETH | real=1.77 random=-1.42 (+/-0.79) p=0.000 REAL _**
FS4 | diag | XRP | real=2.28 random=-2.77 (+/-0.98) p=0.000 REAL **_
FS4 | full | XRP | real=1.25 random=-2.59 (+/-0.85) p=0.000 REAL _**
FS4b | diag | XRP | real=2.11 random=-2.74 (+/-0.94) p=0.000 REAL **_
FS4b | full | XRP | real=1.69 random=-2.66 (+/-1.01) p=0.000 REAL _**
FS4 | diag | SOL | real=0.42 random=-2.37 (+/-1.06) p=0.000 REAL **_
FS4 | full | SOL | real=0.91 random=-2.19 (+/-0.88) p=0.000 REAL _**
FS4b | diag | SOL | real=0.57 random=-2.26 (+/-1.01) p=0.000 REAL **_
FS4b | full | SOL | real=1.20 random=-2.49 (+/-1.04) p=0.000 REAL _**
FS4 | diag | BNB | real=1.90 random=-1.94 (+/-0.91) p=0.000 REAL **_
FS4 | full | BNB | real=1.73 random=-1.53 (+/-0.87) p=0.000 REAL _**
FS4b | diag | BNB | real=1.78 random=-1.76 (+/-0.86) p=0.000 REAL **_
FS4b | full | BNB | real=1.67 random=-1.67 (+/-0.91) p=0.000 REAL _**

--- Permutation summary ---
n_tests n_significant pct_significant med_p_value
feature_set  
FS4 10 10 100.0 0.0
FS4b 10 10 100.0 0.0

======================================================================
TRADE FREQUENCY & COST IMPACT
======================================================================
med_trades med_sharpe med_excess
feature_set  
FS4 92.0 1.52 0.18
FS4b 72.5 1.53 0.16

======================================================================
FINAL RANKING (with costs + hold-out + permutation)
======================================================================
FS4 bp=0.735 (+0.000) med_sharpe=1.52 holdout_sharpe=1.32 beats_bh=100% perm_sig=100%
FS4b bp=0.734 (-0.001) med_sharpe=1.53 holdout_sharpe=1.61 beats_bh=100% perm_sig=100%

======================================================================
OVERFIT VERDICT
======================================================================

FS4: LIKELY REAL (5/5 checks)
PASS:holdout Sharpe>0 PASS:holdout beats BH PASS:perm sig >50% PASS:Sharpe>0 in >70% tests PASS:beats BH in >50% tests

FS4a: PROBABLY OVERFIT (0/0 checks)

FS4b: LIKELY REAL (5/5 checks)
PASS:holdout Sharpe>0 PASS:holdout beats BH PASS:perm sig >50% PASS:Sharpe>0 in >70% tests PASS:beats BH in >50% tests

FS4c: PROBABLY OVERFIT (0/0 checks)

FS4d: PROBABLY OVERFIT (0/0 checks)

FS4e: PROBABLY OVERFIT (0/0 checks)

✅ Saved: fs4_variants_20260416_004246.xlsx
"FS4": [
"ret_1", "ret_5", "ret_20", "vol_10",
"dist_ema_50", "rolling_dd_20",
"bb_percent_b", "atr_norm_14",
"adx_14", "volume_z_20",
],
"FS4b": [
"ret_1", "ret_5", "ret_20", "vol_10",
"dist_ema_50", "choppiness_14",
"bb_percent_b", "atr_norm_14",
"adx_14", "twiggs_money_flow_21",
]

}
