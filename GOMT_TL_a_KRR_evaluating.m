%% GOMT_TL_a_KRR model evaluating
function [MAE,RMSE,MAPE,MASE,error] = GOMT_TL_a_KRR_evaluating(T,predict_Y_Tg,true_Y)

%  Parameters:      T      - Sub-tasks number
%              true_Y      - True targets
%        predict_Y_Tg      - Prediceting targets mataix
%                 MAE      - Mean absolute error
%                RMSE      - Mean absolute percentage error
%                MAPE      - Mean absolute percentage error
%                MASE      - Mean absolute scaled error
%               error      - Error between predict_Y and true_Y

fprintf('*****************************************\n')
fprintf('Model evaluating!!!\n')
fprintf('*****************************************\n')

average_Y = cell(T,1);
error = cell(1,T);
e = cell(T,1);
pe = cell(T,1);
se = cell(T,1);
MAE = cell(T,1);
RMSE = cell(T,1);
MAPE = cell(T,1);
MASE = cell(T,1);


for t=1:T
    average_Y(t) = {mean(true_Y(:,t))};
    error(t) = {true_Y(:,t) - predict_Y_Tg(:,t)};
    e(t) = {abs(error{t})};
    pe(t) = {e{t}./true_Y(:,t)};
    se(t) = {sqrt(mean(true_Y(:,t).^2))+sqrt(mean(predict_Y_Tg(:,t).^2))};
end


for t=1:T
    MAE{t} = mean(e{t});
    RMSE{t} = sqrt(mean(e{t}.^2));
    MAPE{t} = mean(pe{t});
    if size(true_Y, 1) > 1 
        lag_error = true_Y(2:end,t) - true_Y(1:end-1,t); 
        lag_abs_error = abs(lag_error); 
        lag_MAE = mean(lag_abs_error); 
    else
        lag_MAE = NaN; 
    end


    if ~isnan(lag_MAE) && lag_MAE > 0
        MASE{t} = MAE{t} / lag_MAE;
    else
        MASE{t} = NaN; 
    end
end
MAE1 = cell2mat(MAE);
RMSE1 = cell2mat(RMSE);
MAPE1 = cell2mat(MAPE);
MASE1 = cell2mat(MASE);
disp('MAE');
disp(MAE1);
disp('RMSE');
disp(RMSE1);
disp('MAPE');
disp(MAPE1);
disp('MASE');
disp(MASE1);
end
