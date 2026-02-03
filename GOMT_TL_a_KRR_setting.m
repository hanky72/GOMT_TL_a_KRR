%% GOMT_TL_a_KRR model initialization
function  [kernel_0,kernel_t,NUM,W_start,Z_s,Z_Tg,Targets_s,Targets_Tg,predict_Y_Tg,PATTERN_Tg] = GOMT_TL_a_KRR_setting(rank,T,n)
  
%  Parameters:      rank      - The rank of experiment dataset
%                      T      - Sub-tasks number
%                      n      - Length of influence factor
%                    Z_s      - Training dataset inputs (old data)
%              Targets_s      - Data targets (old data),a column vector
%                W_start      - Start location of sliding time-window
%               kernel_s      - Kernel function (old data)
%            predict_Y_s      - Prediceting targets mataix (old data)
%                    NUM      - Training data number
%              PATTERN_s      - The Y_s sets union pattern
%                   Z_Tg      - Training dataset inputs (new data)
%              Targets_Tg     - Data targets (new data),a column vector
%               kernel_Tg     - Kernel function (new data)
%            predict_Y_Tg     - Prediceting targets mataix (new data)
%              PATTERN_Tg     - The Y_Tg sets union pattern

% Initialization
Z_s = cell(T,1);                                  
Targets_s = cell(T,1);
PATTERN_s = cell(T,1);
W_start = 1;
kernel_0 = 'poly';
kernel_t = 'linear'; % poly linear rbf

Z_Tg = cell(T,1);
Targets_Tg = cell(T,1);
PATTERN_Tg = cell(T,1);
predict_Y_Tg = [];

fprintf('*****************************************\n')
fprintf('data loading...,wait a moment!!!\n')
fprintf('*****************************************\n')
%Import the dataset
if rank==1
    load('Australian electricity demand dataset.mat');
elseif rank==2
    load('European load dataset.mat');
else
    fprintf('It is an error!');
end

% The first half of the dataset is old data.
Y_s = Y(1:end/2,:);
for t=1:T
    X_s = Y_s(:,t);
    scale = max(X_s)-min(X_s);
    PATTERN_s(t) = {[scale,min(X_s),max(X_s)]};
    X_s = mapminmax(X_s',0,1);
    NUM = length(X_s);
    data_s = [];
    tag_s = [];
    for i=1:NUM-n
        data_s = [data_s;X_s(i:i+n-1)];
        tag_s = [tag_s;X_s(i+n)];
    end
    Z_s(t) = {data_s}; Targets_s(t) = {tag_s};
end
% The second half of the dataset is new data.
Y_Tg = Y(end/2+1:end,:);
for t=1:T
    X_Tg = Y_Tg(:,t);
    scale = max(X_Tg)-min(X_Tg);
    PATTERN_Tg(t) = {[scale,min(X_Tg),max(X_Tg)]};
    X_Tg = mapminmax(X_Tg',0,1);
    data_Tg = [];
    tag_Tg = [];
    for i=1:NUM-n
        data_Tg = [data_Tg;X_Tg(i:i+n-1)];
        tag_Tg = [tag_Tg;X_Tg(i+n)];
    end
    Z_Tg(t) = {data_Tg}; Targets_Tg(t) = {tag_Tg};
end
end