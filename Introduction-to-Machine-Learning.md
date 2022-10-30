# Goal
Build Neural Network (NN) machinery in javascript that runs in the browser.
* Probably not very efficient, but that's not the goal
* No general lib will be created
* Build artificial NN that is inspired by the actual biological NN
* Get an idea what kind of applications or outcomes can be created

# Biological Neuron
Neuron is the primary component of the nervous system. The brain consists of billions of neurons. They are specialized for processing and transmission of cellular signals.

Show image from [https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron](https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron)

Basic function:
1. Receive signals (or information)
2. Integrate incoming signals. Determine whether or not the information should be passed along.
3. Communicate signal to target cells (e.g. other neurons)

# Artificial neuron
It's a mathematical model inspired by a biological neuron.

Show image from [https://towardsdatascience.com/the-concept-of-artificial-neurons-perceptrons-in-neural-networks-fab22249cbfc](https://towardsdatascience.com/the-concept-of-artificial-neurons-perceptrons-in-neural-networks-fab22249cbfc)

* It is an elementary unit in an artificial neural network
* One or more inputs are separately weighted
* Inputs are summed and passed through a nonlinear function to produce output

One way to model an artificial neuron is the so called [Perceptron](https://towardsdatascience.com/rosenblatts-perceptron-the-very-first-neural-network-37a3ec09038a)introduced by Frank Rosenblatt in 1957. It is based on previous works with some major achievements (e.g. no equal contribution of each signal). He showed that it can actually **learn from data** and came up with a _supervised learning_ algorithm.

# Perceptron

Show image _Perceptron_ from [https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron](https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron)

It's a binary classifier (2 possible output values) of continuous input values.

## 2D Example

Step 1: Multiply all input values with corresponding weight values and then add to calculate the weighted sum.

![equation](http://www.sciweavers.org/tex2img.php?eq=%5Csum_%7Bi%3D0%7D%5E%7B2%7D%20w_%7Bi%7Dx%5E%7Bi%7D%20%3D%20w_0x%5E0%20%2B%20w_1x%5E1%20%2B%20w_2x%5E2&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0)

![equation](https://latex.codecogs.com/svg.image?\sum_{i=0}^{2}&space;w_{i}x^{i}&space;=&space;w_0x^0&space;&plus;&space;w_1x^1&space;&plus;&space;w_2x^2&space;)

<img src="https://latex.codecogs.com/svg.image?\sum_{i=0}^{2}&space;w_{i}x^{i}&space;=&space;w_0x^0&space;&plus;&space;w_1x^1&space;&plus;&space;w_2x^2&space;" title="https://latex.codecogs.com/svg.image?\sum_{i=0}^{2} w_{i}x^{i} = w_0x^0 + w_1x^1 + w_2x^2 " />

Give remarks to Bias.

Step 2: 

Apply activation function f (in case of perceptron a step function)

![equation](http://www.sciweavers.org/tex2img.php?eq=f%28%5Csum_%7Bi%3D0%7D%5E%7B2%7D%20w_%7Bi%7Dx%5E%7Bi%7D%29%20%3D%20%20%5Cbegin%7Bcases%7D1%20%26%20f%28w%2Cx%29%20%3E%3D%200%5C%5C-1%20%26%20sonst%5Cend%7Bcases%7D%20&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0)

![equation](https://latex.codecogs.com/svg.image?f(\sum_{i=0}^{2}&space;w_{i}x^{i})&space;=&space;&space;\begin{cases}1&space;&&space;f(w,x)&space;>=&space;0\\-1&space;&&space;sonst\end{cases}&space;)

<img src="https://latex.codecogs.com/svg.image?\sum_{i=0}^{2}&space;w_{i}x^{i}&space;=&space;w_0x^0&space;&plus;&space;w_1x^1&space;&plus;&space;w_2x^2f(\sum_{i=0}^{2}&space;w_{i}x^{i})&space;=&space;&space;\begin{cases}1&space;&&space;f(w,x)&space;>=&space;0\\-1&space;&&space;sonst\end{cases}&space;" title="https://latex.codecogs.com/svg.image?\sum_{i=0}^{2} w_{i}x^{i} = w_0x^0 + w_1x^1 + w_2x^2f(\sum_{i=0}^{2}&space;w_{i}x^{i})&space;=&space;&space;\begin{cases}1&space;&&space;f(w,x)&space;>=&space;0\\-1&space;&&space;sonst\end{cases} " />

## Coding Example
* [perceptron](https://github.com/goepfert/MachineLearning/tree/master/perceptron)


