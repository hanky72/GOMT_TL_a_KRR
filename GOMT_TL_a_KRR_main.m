%% GOMT_TL_a_KRR_main
function [MAE,RMSE,MAPE,MASE,error,predict_Y_Tg] = GOMT_TL_a_KRR_main(rank,T,N,n,h)
 
%  Parameters:      rank    - The rank of experiment dataset
%                    T      - Sub-tasks number
%                    N      - Width of sliding time-window
%                    n      - Length of influence factor
%                    h      - Length of predicting step
%                  MAE      - Mean absolute error
%                 RMSE      - Root mean squared error
%                 MAPE      - Mean absolute percentage error
%                 MASE      - Mean absolute scaled error
%                error      - Error between predict_Y and true_Y
%          predict_Y_Tg     - Predict targets (new data)

%% 1.GOMT_TL_a_KRR model initialization
[kernel_0,kernel_t,NUM,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,predict_Y_Tg,PATTERN_Tg] = GOMT_TL_a_KRR_setting(rank,T,n);

%% 2.GOMT_TL_a_KRR model parameter settings
mu_s = 2^(-8); mu_Tg = 2^(1); C_s = 2^(-7); C_Tg = 2^(7); parameter_0 = 2^(0); parameter_t = 2^(1);
P_s = 0.3;     P_Tg = 0.5;     V_s = 2^(10); V_Tg = 2^(0);  eta = 1e-5;

%% 3.Solve GOMT_TL_a_KRR (old data) and show parameters
[W_start,lamda_s,lamda_array_s,train_A_s,train_Y_s,train_data_s] = GOMT_TL_a_KRR_s_training(T,N,mu_s,C_s,parameter_0,parameter_t,V_s,P_s,kernel_0,kernel_t,W_start,Z_s,Targets_s);

%% 4.Solve GOMT_TL_a_KRR (new data) and show parameters
[eta_1,W_start,lamda_array_Tg,train_A_Tg,train_Y_Tg] = GOMT_TL_a_KRR_Tg_training(T,N,mu_Tg,C_Tg,parameter_0,parameter_t,V_Tg,P_Tg,kernel_0,kernel_t,eta,W_start,Z_Tg,Targets_Tg,lamda_s,train_A_s,train_data_s);

%% 5.Apply GOMT_TL_a_KRR for first-round prediction, denormalize and output results
[W_start,predict_h] = GOMT_TL_a_KRR_predicting(T,N,h,parameter_0,parameter_t,kernel_0,kernel_t,eta,eta_1,W_start,Z_Tg,PATTERN_Tg,lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg);
predict_Y_Tg = [predict_Y_Tg;predict_h];

%% 6.Update GOMT_TL_a_KRR model with remaining samples to predict future data points; iterate until all samples are predicted
[predict_Y_Tg] = GOMT_TL_a_KRR_prediction_updating(T,N,n,h,mu_s,mu_Tg,C_s,C_Tg,parameter_0,parameter_t,V_s,V_Tg,P_s,P_Tg,kernel_0,kernel_t,eta,eta_1,NUM,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,predict_Y_Tg,PATTERN_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg);

%% 7.Evaluate GOMT_TL_a_KRR model, output evaluation metrics and prediction errors
true_Y = cell(1,T);
for i=1:T
    true_Y{i} = Targets_Tg{i}(N+1:end)*PATTERN_Tg{i}(1)+PATTERN_Tg{i}(2);
end
true_Y = cell2mat(true_Y);
[MAE,RMSE,MAPE,MASE,error] = GOMT_TL_a_KRR_evaluating(T,predict_Y_Tg,true_Y);

end
