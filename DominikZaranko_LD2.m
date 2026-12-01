hLayers = 8;

y = @(x) ((1 + 0.6 * sin(2 * pi * x / 0.7)) + 0.3 * sin(2 * pi * x)) / 2;
phi1 = @(v) 1./(1+exp(-v));
phi2 = @(v) v;
eta = 0.01;

W1 = randn(hLayers, 1); % input to hidden
b1 = randn(hLayers, 1); % hidden neuron
W2 = randn(hLayers, 1); % hidden to output
b2 = randn(1);          % output neuron

%% Training
for i = 1:5000
    for x = linspace(0, 1, 2000)
        y1 = phi1(W1 .* x + b1);                    % [6x1] * [1x1] + [6x1] = [6x1]
        yHat = phi2(sum(W2 .* y1) + b2);            % [6x1] .* [6x1] + [1x1] = [1x1]
    
        delta2 = yHat - y(x);                       % [1x1] output errors
        dW2 = y1 * delta2;                          % [6x1] between hidden layer and output
        db2 = delta2;                               % [1x1]
        delta1 = (W2 .* delta2) .* y1.*(1 - y1);    % [6x1].*[6x1]
        dW1 = delta1 * x;                           % between input and hidden layer
        db1 = delta1;                               % [6x1]
    
        W2 = W2 - dW2 .* eta;                       % [6x1] - [6x1].*[1x1]
        b2 = b2 - db2 * eta;                        % [1x1] - [1x1].*[1x1]
        W1 = W1 - dW1 .* eta;                       % [6x1] - [6x1].*[1x1]
        b1 = b1 - db1 .* eta;                       % [6x1] - [6x1].*[1x1]
    end
end

%% Inference
x = linspace(0, 1, 20);
yHat = zeros(numel(x), 1);
for idx = 1:numel(x)
        y1 = phi1(W1 .* x(idx) + b1);
        yHat(idx) = phi2(sum(W2 .* y1) + b2);
end

figure
plot(x, y(x), 'k-', 'LineWidth', 1.5)
hold on
plot(x, yHat, 'r--', 'LineWidth', 1.5)
grid on
xlabel('x')
ylabel('y')
legend('Target', 'MLP approximation', 'Location', 'best')
title('MLP Training Result')
