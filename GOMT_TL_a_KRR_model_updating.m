%% Update of the GOMT_TL_a_KRR Model
function       [lamda_array_s,lamda_array_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg,W_start] = GOMT_TL_a_KRR_model_updating(T,N,h,mu_s,mu_Tg,C_s,C_Tg,parameter_0,parameter_t,V_s,V_Tg,P_s,P_Tg,kernel_0,kernel_t,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,train_A_s,train_A_Tg,train_Y_s,train_Y_Tg,eta)


if (nargin~=25)    % check correct number of arguments
    help GOMT_TL_a_KELM_prediction_updating
    disp('the  wrong usage of the  function GOMT_TL_a_KRR_prediction_updating!')
else
    fprintf('*****************************************\n')
    fprintf('Model updating!!!\n')
    fprintf('*****************************************\n')
end

for t=1:T
    old_data_s = train_A_s{t}(h+1:N,:);
    old_data_Tg = train_A_Tg{t}(h+1:N,:);
    old_tag_s = train_Y_s{t}(h+1:N,:);
    old_tag_Tg = train_Y_Tg{t}(h+1:N,:);
    new_data_s = Z_s{t}(W_start+N:W_start+N+h-1,:);
    new_data_Tg = Z_Tg{t}(W_start+N:W_start+N+h-1,:);
    new_tag_s = Targets_s{t}(W_start+N:W_start+N+h-1);
    new_tag_Tg = Targets_Tg{t}(W_start+N:W_start+N+h-1);
    train_A_s{t} = [old_data_s;new_data_s];
    train_A_Tg{t} = [old_data_Tg;new_data_Tg];
    train_Y_s{t} = [old_tag_s;new_tag_s];
    train_Y_Tg{t} = [old_tag_Tg;new_tag_Tg];
end

block_W = zeros(N);                                          
W_s = cell(T,T);                                               
W_Tg = cell(T,T);                            
W_sTg = cell(T,T);                        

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

w_s = cell2mat(W_s);
w_Tg = cell2mat(W_Tg);                           
w_sTg = cell2mat(W_sTg);                               
train_data_s = cell2mat(train_A_s);                  
train_tag_s = cell2mat(train_Y_s);
train_data_Tg = cell2mat(train_A_Tg);                  
train_tag_Tg = cell2mat(train_Y_Tg);

sub_num_s = length(train_Y_s{1});              
sub_num_Tg = length(train_Y_Tg{1});
n_s = size(train_data_s,1);                   
n_Tg = size(train_data_Tg,1);
En_s = eye(n_s);                                    
En_Tg = eye(n_Tg);                     


Q_s = kernel_calculating(kernel_0,train_data_s,train_data_s,parameter_0);
Q_s = (Q_s+Q_s')/2;

e0 = 1e-5;
R_s = Q_s + (T/mu_s)*w_s;
H_s = [R_s+En_s/(4*C_s*P_s^2),-R_s+En_s/(4*C_s*P_s*(1-P_s));
    -R_s+En_s/(4*C_s*P_s*(1-P_s)),R_s+En_s/(4*C_s*(1-P_s)^2)]; 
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

Q_Tg = kernel_calculating(kernel_0,train_data_Tg,train_data_Tg,parameter_0);
Q_Tg = (Q_Tg+Q_Tg')/2;

Q_sTg = kernel_calculating(kernel_0,train_data_Tg,train_data_s,parameter_0);
Q_sTg = (Q_sTg+Q_sTg')/2;

eta_1 = (mu_Tg/T) + eta;
e0 = 1e-5;
R_Tg = (1/(1+eta))*Q_Tg + (1/eta_1)*w_Tg;
H_Tg = [R_Tg+En_Tg/(4*C_Tg*P_Tg^2),-R_Tg+En_Tg/(4*C_Tg*P_Tg*(1-P_Tg));
    -R_Tg+En_Tg/(4*C_Tg*P_Tg*(1-P_Tg)),R_Tg+En_Tg/(4*C_Tg*(1-P_Tg)^2)];     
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
