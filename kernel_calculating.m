%% 核函数计算程序
function k = kernel_calculating(kernel,u,v,parameter)
%  Usage: k = kernel_calculating(kernel,u,v,parameter)
%
%  Parameters: kernel    - Kernel type
%                 u,v    - Kernel arguments
%  
% kernel type: 'poly'    - parameter is degree of polynomial
%              'rbf'     - parameter is width of rbfs (sigma)
%              'sigmoid' - p1 is scale, p2 is offset
%              'bspline' - p1 is degree of bspline
%              'fourier' - p1 is degree
%              'erfb'    - p1 is width of rbfs (sigma)
%              'anova'   - p1 is max order of terms
%              
%  Author: Zhc
%Datetime:2020-05-15

if (nargin < 3)     % check correct number of arguments
    help kernel_calculation
else
    switch lower(kernel)
        case 'linear'
            k = u*v';
        case 'poly'
            w = u*v'+1;
            k = w.^parameter;
        case 'rbf'
            w1 = sum(u.^2,2)*ones(1,size(v,1));
            w2 = sum(v.^2,2)*ones(1,size(u,1));
            w = w1-2*u*v'+w2';
            k = exp(-w./(2*parameter^2));
        case 'erbf'
            w1 = sum(u.^2,2)*ones(1,size(u,1));
            w2 = sum(v.^2,2)*ones(1,size(v,1));
            w = w1-2*(u*v')+w2';
            k = exp(-sqrt(w)./(2*parameter^2));
        %后续未使用
        case 'sigmoid'
            w = u*v';
            k = tanh(parameter1*w/size(w,1) + parameter2);
        case 'fourier'
            z = sin(p1 + 1/2)*2*ones(length(u),1);
            i = find(u-v);
            z(i) = sin(p1 + 1/2)*(u(i)-v(i))./sin((u(i)-v(i))/2);
            k = prod(z);
        case 'spline'
            z = 1 + u.*v + (1/2)*u.*v.*min(u,v) - (1/6)*(min(u,v)).^3;
            k = prod(z);
        case 'bspline'
            z = 0;
            for r = 0: 2*(p1+1)
                z = z + (-1)^r*binomial(2*(p1+1),r)*(max(0,u-v + p1+1 - r)).^(2*p1 + 1);
            end
            k = prod(z);
        case 'anovaspline1'
            z = 1 + u.*v + u.*v.*min(u,v) - ((u+v)/2).*(min(u,v)).^2 + (1/3)*(min(u,v)).^3;
            k = prod(z); 
        case 'anovaspline2'
            z = 1 + u.*v + (u.*v).^2 + (u.*v).^2.*min(u,v) - u.*v.*(u+v).*(min(u,v)).^2 + (1/3)*(u.^2 + 4*u.*v + v.^2).*(min(u,v)).^3 - (1/2)*(u+v).*(min(u,v)).^4 + (1/5)*(min(u,v)).^5;
            k = prod(z);
        case 'anovaspline3'
            z = 1 + u.*v + (u.*v).^2 + (u.*v).^3 + (u.*v).^3.*min(u,v) - (3/2)*(u.*v).^2.*(u+v).*(min(u,v)).^2 + u.*v.*(u.^2 + 3*u.*v + v.^2).*(min(u,v)).^3 - (1/4)*(u.^3 + 9*u.^2.*v + 9*u.*v.^2 + v.^3).*(min(u,v)).^4 + (3/5)*(u.^2 + 3*u.*v + v.^2).*(min(u,v)).^5 - (1/2)*(u+v).*(min(u,v)).^6 + (1/7)*(min(u,v)).^7;
            k = prod(z);
        case 'anovabspline'
            z = 0;
            for r = 0: 2*(p1+1)
                z = z + (-1)^r*binomial(2*(p1+1),r)*(max(0,u-v + p1+1 - r)).^(2*p1 + 1);
            end
            k = prod(1 + z);
        otherwise
            k = u*v';
    end
end
end
