%% Apply GOMT_TL_a_KRR for first-round prediction, denormalize and output results
function [W_start,predict_h] = GOMT_TL_a_KRR_predicting(T,N,h,parameter_0,parameter_t,kernel_0,kernel_t,eta,eta_1,W_start,Z_Tg,PATTERN_Tg,lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg)

%  Parameters:       T    - Sub-tasks number
%                mu_Tg    - Task coupling parameter (new data)
%                 Z_Tg    - Training dataset inputs (new data),each row is a data
%           train_A_Tg    - Training data (new data)
%                    N    - Width of sliding time-window
%                    h    - Length of predicting step
%              W_start    - Start location of sliding time-windo
%             lamda_Tg    - Common component vector - task-specific component vector
%            kernel_Tg    - Kernel function (new data)
%         parameter_Tg    - Kernel function parameter (new data)
%           PATTERN_Tg    - The Y_Tg sets union pattern
%            predict_h    - Prediceting targets
%                eta      - transfer learning parameter


if (nargin ~= 16)
    help GOMT_TL_a_KRR_predicting
else
    fprintf('*****************************************\n')
    fprintf('Model predicting!!!\n')
    fprintf('*****************************************\n')
end

test_A_Tg = cell(T,1);
parfor i=1:T
    test_A_Tg(i) = {Z_Tg{i}(W_start+N:W_start+N+h-1,:)};
end
p = N;   
q = h;   
test_CK_Tg = cell(T,T); 
test_SK_Tg = cell(T,1); 
test_CK_s = cell(T,T);  
test_SK_s = cell(T,1);
predict_h = zeros(h,T);

for t=1:T
    for s=1:T
        M = kernel_calculating(kernel_0,train_A_Tg{s},test_A_Tg{t},parameter_0);
        test_CK_Tg(t,s) = {M};                        
    end
end

parfor t=1:T
    N = kernel_calculating(kernel_t,train_A_Tg{t},test_A_Tg{t},parameter_t);
    test_SK_Tg(t) = {N};                              
end

for t=1:T
    for s=1:T
        M = kernel_calculating(kernel_0,train_A_s{s},test_A_Tg{t},parameter_0);
        test_CK_s(t,s) = {M};                        
    end
end

parfor t=1:T
    N = kernel_calculating(kernel_t,train_A_s{t},test_A_Tg{t},parameter_t);
    test_SK_s(t) = {N};                              
end



for t=1:T
    common_part_s = zeros(q,1);
    common_part_Tg = zeros(q,1);    
    for i=1:T
        common_part_s = common_part_s + eta*test_CK_s{t,i}'*lamda_array_s{i};
        common_part_Tg = common_part_Tg + test_CK_Tg{t,i}'*lamda_array_Tg{i};        
    end
    secret_part_s = eta*test_SK_s{t}'*lamda_array_s{t};
    secret_part_Tg = test_SK_Tg{t}'*lamda_array_Tg{t};    

    predict_h(:,t) =  (1/(1+eta))*(common_part_s + common_part_Tg) + (1/eta_1)*(secret_part_s + secret_part_Tg);  
end

parfor i=1:T
    predict_h(:,i) = predict_h(:,i)*PATTERN_Tg{i}(1)+PATTERN_Tg{i}(2);
end
end
