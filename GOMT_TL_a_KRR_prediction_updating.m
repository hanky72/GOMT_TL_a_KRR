%% Update GOMT_TL_a_KRR model with remaining samples to predict future data points; iterate until all samples are predicted
function  [predict_Y_Tg] = GOMT_TL_a_KRR_prediction_updating(T,N,n,h,mu_s,mu_Tg,C_s,C_Tg,parameter_0,parameter_t,V_s,V_Tg,P_s,P_Tg,kernel_0,kernel_t,eta,eta_1,NUM,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,predict_Y_Tg,PATTERN_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg)

%  Parameters:       predict_Y_Tg      - Prediceting targets mataix (new data)      



if (nargin~=30)    % check correct number of arguments
    help GOMT_TL_a_KRR_prediction_updating
    disp('the  wrong usage of the  function GOMT_TL_a_KRR_prediction_updating!')
else
    fprintf('*****************************************\n')
    fprintf('Prediction updating!!!\n')
    fprintf('*****************************************\n')
end

W_end_Tg = W_start+N-1;
num_Tg = NUM-W_end_Tg;

while(num_Tg>n)
    if num_Tg>=n+2*h
        [lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg,W_start] = GOMT_TL_a_KRR_model_updating(T,N,h,mu_s,mu_Tg,C_s,C_Tg,parameter_0,parameter_t,V_s,V_Tg,P_s,P_Tg,kernel_0,kernel_t,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg,eta);
        W_start = W_start+h;
        [W_start,predict_h] = GOMT_TL_a_KRR_predicting(T,N,h,parameter_0,parameter_t,kernel_0,kernel_t,eta,eta_1,W_start,Z_Tg,PATTERN_Tg,lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg);
    elseif num_Tg>=n+h
        [lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg,W_start] = GOMT_TL_a_KRR_model_updating(T,N,h,mu_s,mu_Tg,C_s,C_Tg,parameter_0,parameter_t,V_s,V_Tg,P_s,P_Tg,kernel_0,kernel_t,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg,eta);
        W_start = W_start+h;
        end_step = num_Tg-n-h;
        [W_start,predict_h] = GOMT_TL_a_KRR_predicting(T,N,end_step,parameter_0,parameter_t,kernel_0,kernel_t,eta,eta_1,W_start,Z_Tg,PATTERN_Tg,lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg);
    else
        break
    end
    predict_Y_Tg = [predict_Y_Tg;predict_h];
    W_end_Tg = W_start+N-1;
    num_Tg = NUM-W_end_Tg;
end
end
