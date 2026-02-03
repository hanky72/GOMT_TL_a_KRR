%% Solve GOMT_TL_a_KRR (new data) and show parameters
function  [eta_1,W_start,lamda_array_Tg,train_A_Tg,train_Y_Tg] = GOMT_TL_a_KRR_Tg_training(T,N,mu_Tg,C_Tg,parameter_0,parameter_t,V_Tg,P_Tg,kernel_0,kernel_t,eta,W_start,Z_Tg,Targets_Tg,lamda_s,train_A_s,train_data_s)

%  Parameters:       T        - Sub-tasks number
%                   mu_Tg     - Task coupling parameter (new data)
%                    C_Tg     - Regularization parameter of ridge regression (new data)
%                     Z_s     - Training dataset inputs,each row is a data (old data)
%                    Z_Tg     - Training dataset inputs,each row is a data (new data)
%              Targets_s      - Data targets (old data),a column vector
%              Targets_Tg     - Data targets (new data),a column vector
%                      N      - Width of sliding time-window
%                 W_start     - Start location of sliding time-window
%               kernel_Tg     - Kernel function (new data)
%            parameter_Tg     - Kernel function parameter (new data)
%              train_A_s      - Training data (old data)
%              train_Y_s      - Training targets (old data)
%                    W_s      - Sub-tasks matrix (old data)
%                lamda_s      - Common component vector - task-specific component vector
%                    eta      - transfer learning parameter
%                   P_Tg      - loss function parameter (new data)
%                lamda_s      - Common component vector - task-specific component vector


if (nargin~=17)    % check correct number of arguments
    help OMT_TL_KELM_Tg_training
    disp('the  wrong usage of the  function GOMT_TL_a_KRR_Tg_training!')
else
    fprintf('*****************************************\n')
    fprintf('Model training with new data is in progress!!!\n')
    fprintf('*****************************************\n')
end
% Sequence training segments are extracted according to the current time window for model training.
train_A_Tg = cell(T,1);                                      
train_Y_Tg = cell(T,1);                                   
parfor i=1:T                                                 
    train_A_Tg(i) = {Z_Tg{i}(W_start:W_start+N-1,:)};        
    train_Y_Tg(i) = {Targets_Tg{i}(W_start:W_start+N-1,:)}; 
end

block_W = zeros(N);                                       
W_Tg = cell(T,T);   
W_sTg = cell(T,T);

% Construct the subdiagonal kernel matrix W_Tg
parfor s=1:T                                                 
    for t=1:T                                               
        u_Tg = block_W;                                    
        if s==t                                          
            v_Tg = kernel_calculating(kernel_t,train_A_Tg{s},train_A_Tg{s},parameter_t); 
            v_Tg = (v_Tg+v_Tg')/2;                                   
            W_Tg(s,t) = {v_Tg};                                 
        else
            W_Tg(s,t) = {u_Tg};                            
        end
    end
end
w_Tg = cell2mat(W_Tg);                                       
% Construct the subdiagonal kernel matrix W_sTg
parfor s=1:T                                         
    for t=1:T                                         
        u_sTg = block_W;                                 
        if s==t                                            
            v_sTg = kernel_calculating(kernel_t,train_A_Tg{s},train_A_s{s},parameter_t);  
            v_sTg = (v_sTg+v_sTg')/2;                      
                              
            W_sTg(s,t) = {v_sTg};                            
        else
            W_sTg(s,t) = {u_sTg};                          
        end
    end
end
w_sTg = cell2mat(W_sTg);                                        

train_data_Tg = cell2mat(train_A_Tg);                          
train_tag_Tg = cell2mat(train_Y_Tg);
n_Tg = size(train_data_Tg,1);
sub_num_Tg = length(train_Y_Tg{1});
En = eye(n_Tg);                                                 

% Construct the total kernel matrix Q_Tg
Q_Tg = kernel_calculating(kernel_0,train_data_Tg,train_data_Tg,parameter_0);
Q_Tg = (Q_Tg+Q_Tg')/2;
% Construct the total kernel matrix Q_sTg
Q_sTg = kernel_calculating(kernel_0,train_data_Tg,train_data_s,parameter_0);
Q_sTg = (Q_sTg+Q_sTg')/2;
% Formulate the constrained optimization problem
eta_1 = (mu_Tg/T) + eta;
e0 = 1e-5;
R_Tg = (1/(1+eta))*Q_Tg + (1/eta_1)*w_Tg;
H_Tg = [R_Tg+En/(4*C_Tg*P_Tg^2),-R_Tg+En/(4*C_Tg*P_Tg*(1-P_Tg));
    -R_Tg+En/(4*C_Tg*P_Tg*(1-P_Tg)),R_Tg+En/(4*C_Tg*(1-P_Tg)^2)];    
H_Tg = (H_Tg+H_Tg')/2;
H_Tg = H_Tg+e0*eye(size(H_Tg));

R_sTg = (1/(1+eta))*Q_sTg - (1/eta_1)*w_sTg;
R_sTg = eta*R_sTg*lamda_s;
f_Tg = [-train_tag_Tg'+ R_sTg',train_tag_Tg' - R_sTg'];               
lb = zeros(2*n_Tg,1);                                        
ub = (V_Tg/2)*ones(2*n_Tg,1);

x_Tg = quadprog(H_Tg,f_Tg,[],[],[],[],lb,ub);
lamda_Tg = x_Tg(1:n_Tg)-x_Tg(n_Tg+1:end);

lamda_array_Tg = cell(T,1);
for t=1:T
    lamda_array_Tg(t) = {lamda_Tg((t-1)*sub_num_Tg+1:t*sub_num_Tg)};   
end

end
