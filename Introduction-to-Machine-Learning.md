# Goal
Build Neural Network (NN) machinery in javascript that runs in the browser.
* Probably not very efficient, but that's not the goal
* No general lib will be created
* Build artificial NN that is inspired by the actual biological NN
* Get an idea what kind of applications or outcomes can be created

# Biological Neuron
Neuron is the primary component of the nervous system. The brain consists of billions of neurons. They are specialized for processing and transmission of cellualar signals.

Show image from [https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron](https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron)

Basic function:
1. Receive signals (or information)
2. Integrate incoming signals. Determine whetaer or not the information should be passed along.
3. Communicate signal to target cells (e.g. other neurons)

# Artificial neuron
It's a mathematical model inspired by a biological neuron.

Show image from [https://towardsdatascience.com/the-concept-of-artificial-neurons-perceptrons-in-neural-networks-fab22249cbfc](https://towardsdatascience.com/the-concept-of-artificial-neurons-perceptrons-in-neural-networks-fab22249cbfc)

* It is an elementary unit in an artificial neural network
* One or more inputs are separately weighted
* Inputs are summed and passed through a nonlinear function to produce output

One way to model an artificial neuron is the so called [Perceptron](https://towardsdatascience.com/rosenblatts-perceptron-the-very-first-neural-network-37a3ec09038a)introduced by Frank Rosenblatt in 1957. It is based on previous works with some major achievements (e.g. no equal contribution of each signal). He showed that it can actually **learn from data** and came up with a _supervised learning_ algorithm.

# Perceptron

Show image from [https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron](https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron)

It's a binary classifier (2 possible output values) of continuous input values.

## Example
* [perceptron](https://github.com/goepfert/MachineLearning/tree/master/perceptron)


