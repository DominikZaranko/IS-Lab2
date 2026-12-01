hLayers = 8;

f = @(x1, x2) ((1 + 0.6 * sin(2 * pi * x1 / 0.7)) + 0.3 * sin(2 * pi * x2)) / 2;
phi1 = @(v) 1./(1+exp(-v));
phi2 = @(v) v;
eta = 0.05;
epochs = 5000;


W1 = randn(hLayers, 2); % x,y input to hidden
b1 = randn(hLayers, 1); % hidden neuron
W2 = randn(hLayers, 1); % hidden to output
b2 = randn(1);          % output neuron

%% Training
for i = 1:epochs
    for x1 = linspace(0, 1, 200)
        for x2 = linspace(0, 1, 200)
            y1 = phi1(W1 * [x1;x2] + b1);               % [6x2] * [2x1] + [6x1] = [6x1]
            yHat = phi2(W2' * y1 + b2);                 % [6x1] .* [6x1] + [1x1] = [1x1]
        
            delta2 = yHat - f(x1, x2);                  % [1x1] output errors
            dW2 = y1 * delta2;                          % [6x1] between hidden layer and output
            db2 = delta2;                               % [1x1]
            delta1 = (W2 .* delta2) .* y1.*(1 - y1);    % [6x1].*[6x1]
            dW1 = delta1 * [x1, x2];                    % [6x1]*[1x2] = [6x2] between input and hidden layer
            db1 = delta1;                               % [6x1]
        
            W2 = W2 - dW2 .* eta;                       % [6x1] - [6x1].*[1x1]
            b2 = b2 - db2 * eta;                        % [1x1] - [1x1].*[1x1]
            W1 = W1 - dW1 .* eta;                       % [6x2] - [6x2].*[1x1]
            b1 = b1 - db1 .* eta;                       % [6x1] - [6x1].*[1x1]
        end
    end
    fprintf("%f%%\n",i/epochs*100)
end

%% Inference
x1Vec = linspace(0, 1, 20);
x2Vec = linspace(0, 1, 20);
[X1, X2] = meshgrid(x1Vec, x2Vec);

YTrue = f(X1, X2);
YHat = zeros(size(X1));

for idx = 1:numel(X1)
    x1 = X1(idx);
    x2 = X2(idx);

    y1 = phi1(W1 * [x1; x2] + b1);
    YHat(idx) = phi2(W2' * y1 + b2);
end

figure
hTarget = surf(X1, X2, YTrue, 'FaceColor', 'none', 'EdgeColor', 'k');
hold on
hPred = surf(X1, X2, YHat, 'EdgeColor', 'none', 'FaceAlpha', 0.7);
xlabel('x1')
ylabel('x2')
zlabel('y')
title('Target vs Network Output')
grid on
legend([hTarget hPred], {'Target', 'Network Output'}, 'Location', 'best')


