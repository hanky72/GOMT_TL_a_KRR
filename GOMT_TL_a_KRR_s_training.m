%% Solve GOMT_TL_a_KRR (old data) and show parameters
function  [W_start,lamda_s,lamda_array_s,train_A_s,train_Y_s,train_data_s] = GOMT_TL_a_KRR_s_training(T,N,mu_s,C_s,parameter_0,parameter_t,V_s,P_s,kernel_0,kernel_t,W_start,Z_s,Targets_s)

%  Parameters:         T      - Sub-tasks number
%                   mu_s      - Task coupling parameter (old data)
%                    C_s      - Regularization parameter of ridge regression (old data)
%                    Z_s      - Training dataset inputs,each row is a data (old data)
%              Targets_s      - Data targets (old data),a column vector
%                      N      - Width of sliding time-window
%                W_start      - Start location of sliding time-window
%               kernel_s      - Kernel function (old data)
%            parameter_s      - Kernel function parameter (old data)
%                    P_s      - loss function parameter (old data)
%              train_A_s      - Training data (old data)
%              train_Y_s      - Training targets (old data)
%                    W_s      - Sub-tasks matrix (old data)
%                lamda_s      - Common component vector - task-specific component vector


if (nargin~=13)    % check correct number of arguments
    help OMT_TL_KELM_s_training
    disp('the  wrong usage of the  function GOMT_TL_a_KRR_s_training!')
else
    fprintf('*****************************************\n')
    fprintf('Model training with old data is in progress!!!\n')
    fprintf('*****************************************\n')
end
% Sequence training segments are extracted according to the current time window for model training.
train_A_s = cell(T,1);                                         
train_Y_s = cell(T,1);                                        
parfor i=1:T                                                  
    train_A_s(i) = {Z_s{i}(W_start:W_start+N-1,:)};      
    train_Y_s(i) = {Targets_s{i}(W_start:W_start+N-1,:)};  
end

block_W = zeros(N);                                           
W_s = cell(T,T);                                           

% Construct the subdiagonal kernel matrix W_s
parfor s=1:T                                                   
    for t=1:T                                                  
        u_s = block_W;                                   
        if s==t                                    
            v_s = kernel_calculating(kernel_t,train_A_s{s},train_A_s{s},parameter_t);
            v_s = (v_s+v_s')/2;                                   
            W_s(s,t) = {v_s};              
        else
            W_s(s,t) = {u_s};  
        end
    end
end
w_s = cell2mat(W_s);                                           

train_data_s = cell2mat(train_A_s);                     
train_tag_s = cell2mat(train_Y_s);
sub_num_s = length(train_Y_s{1});                    
n_s = size(train_data_s,1);                       
En = eye(n_s);                               
% Construct the total kernel matrix Q_s
Q_s = kernel_calculating(kernel_0,train_data_s,train_data_s,parameter_0);
Q_s = (Q_s+Q_s')/2;
% Formulate the constrained optimization problem
e0 = 1e-5;
R_s = Q_s + (T/mu_s)*w_s;
H_s = [R_s+En/(4*C_s*P_s^2),-R_s+En/(4*C_s*P_s*(1-P_s));
    -R_s+En/(4*C_s*P_s*(1-P_s)),R_s+En/(4*C_s*(1-P_s)^2)];    
H_s = (H_s+H_s')/2;
H_s = H_s+e0*eye(size(H_s));
f_s = [-train_tag_s',train_tag_s'];                           
lb = zeros(2*n_s,1);                                      
ub = (V_s/2)*ones(2*n_s,1);

x_s = quadprog(H_s,f_s,[],[],[],[],lb,ub);
lamda_s = x_s(1:n_s)-x_s(n_s+1:end);                               

lamda_array_s = cell(T,1);                                   
for t=1:T
    lamda_array_s(t) = {lamda_s((t-1)*sub_num_s+1:t*sub_num_s)};
end

end
