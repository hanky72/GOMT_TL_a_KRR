%% Generalized multitask kernel ridge regression enhanced via online transfer learning strategy
close all
clear
clc

data_source = 2; T = 3; N = 100; n = 20; h = 10 ;
parfor xx=1:1
[MAE,RMSE,MAPE,MASE,error,predict_Y_Tg] = GOMT_TL_a_KRR_main(data_source,T,N,n,h);
end