[Training, Validation and Test](https://towardsdatascience.com/train-validation-and-test-sets-72cb40cba9e7)# Goal
Building a Neural Network (NN) machinery in javascript that runs in the browser.
* Probably not very efficient, but that's not the goal
* No general lib will be created
* Build artificial NN that is inspired by the actual biological NN
* Create some demo application or examples to see it live
* Get an idea what kind of applications or outcomes can be created

# Biological Neuron
A neuron is the primary component of the nervous system. The brain consists of billions of interconnected neurons. They are specialized for processing and transmission of cellular signals (chemical or electrical).

:link: Show image from [https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron](https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron)

Basic function:
1. Receive signals (or information)
2. Integrate incoming signals. Determine whether or not the information should be passed along.
3. Communicate signal to target cells (e.g. other neurons)

An artificial neuron tries to mimic such basic function by algebra.

# Artificial Neuron
It's a mathematical model inspired by a biological neuron.

:link: Show image from [https://towardsdatascience.com/the-concept-of-artificial-neurons-perceptrons-in-neural-networks-fab22249cbfc](https://towardsdatascience.com/the-concept-of-artificial-neurons-perceptrons-in-neural-networks-fab22249cbfc)

* It is an elementary unit in an artificial neural network
* One or more inputs are separately weighted
* Inputs are summed and passed through a nonlinear function to produce output

One way to model an artificial neuron is the so called [Perceptron](https://towardsdatascience.com/rosenblatts-perceptron-the-very-first-neural-network-37a3ec09038a) introduced by Frank Rosenblatt in 1957. It is based on previous works with some major achievements (e.g. individual instead of equal contribution of each input signal). He showed that it can actually **learn from data** and came up with a **supervised learning** algorithm.

# Perceptron

:link: Show image _Perceptron_ from [https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron](https://www.simplilearn.com/tutorials/deep-learning-tutorial/perceptron)

It's a binary classifier (2 possible output values) of continuous input values.

## 2D Example

**Step 1:**\
Multiply all input values with corresponding weight values and then add them to **calculate a weighted sum**.

<img src="https://latex.codecogs.com/svg.image?\sum_{i=0}^{2}&space;w_{i}x^{i}&space;=&space;w_0x^0&space;&plus;&space;w_1x^1&space;&plus;&space;w_2x^2&space;" title="https://latex.codecogs.com/svg.image?\sum_{i=0}^{2} w_{i}x^{i} = w_0x^0 + w_1x^1 + w_2x^2 " />

:warning: Give remarks to $i=0$. This Bias input is always activated, i.e. $x^0 = 1$.

**Step 2:**\
Apply activation function $f$ (in case of Perceptron it's a step function $\to$ binary output)

<img src="https://latex.codecogs.com/svg.image?f(\sum_{i=0}^{2}&space;w_{i}x^{i})&space;=&space;&space;\begin{cases}1&space;&&space;f(w,x)&space;>=&space;0\\-1&space;&&space;sonst\end{cases}&space;" title="https://latex.codecogs.com/svg.image?f(\sum_{i=0}^{2}&space;w_{i}x^{i})&space;=&space;&space;\begin{cases}1&space;&&space;f(w,x)&space;>=&space;0\\-1&space;&&space;sonst\end{cases} " />

**Note:**\
Given a set of weights for each input connection the input variables are mapped to one (binary) output value. And that's either 1 or -1, but in principle it can be any two different numbers. This can be used for classifying input data. Adjusting the weights in some procedure to match some theory is the learning process. In this case the learning process is _supervised_ since we train it with known data. After learning has finished, the network consists of a certain number of inputs and outputs and a network topology (in this case, only one Perceptron) together with their adjusted knobs or dials (the weights). The rest is algebra.

### Geometric interpretations

**Bias**:\
A tunable shift or offset. See e.g. this explanation on [stackoverflow](https://stackoverflow.com/questions/2480650/what-is-the-role-of-the-bias-in-neural-networks)

**Decision boundery** $f = 0$:

$w_0 + w_1x^1 + w_2x^2 = 0$,<br>

$x^1 = -\frac{w_2}{w_1} x^2 - \frac{w_0}{w_1}$

This is a linear equation within the parameter space, $y=mx+n$!

In general (for a single layer Perceptron):
* n-dim Problem (i.e. n independent input variables): decision boundery is a hyperplane (dim = n-1)
* Thus the problem must be linear separable (give/draw example where it's not, i.e. where a single Perceptron cannot classify, e.g. XOR problem, which we will talk about later)
* Bias needed (see linear equation) but fits in smoothly into equations 

Questions:
* How to initialize weights?
* And how does (supervised) learning work?
* Are there any other kinds of activation functions?

## Perceptron algorithm

My first guess was that one should define some error function to be minimized (*) and then differentiate this error function wrt to the weights. But this is a function of the activation function which in this case is not continuously differentiable. Which turns out is not the main issue. It's because its derivative is zero most of the time.

(*) Find the minimum / optimum of the weights that in total do the _best_ separation.

But Rosenberg came up with an intuitive procedure for the training phase (see e.g. [Perceptron Algorithm, Cornell lecture](https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote03.html) or [Perceptron, wikipedia](https://en.wikipedia.org/wiki/Perceptron)):

* Initialize weights (e.g. randomly between -1 and 1, or all zero)
* Calculate Prediction or Guess (the output of a given input dataset) for each sample in training dataset.
* Compare Prediction with Target, the _KPI_ is $(target - prediction)$

**Case 1** - correct Prediction 
* $(target - prediction) = 0$, nothing to do

**Case 2** - wrong prediction 

<img src="https://latex.codecogs.com/svg.image?(target&space;-&space;prediction)&space;=&space;\begin{cases}&space;1-0&space;=&space;1:&space;\\&space;0-1&space;=&space;-1\end{cases}&space;" title="https://latex.codecogs.com/svg.image?(target - prediction) = \begin{cases} 1-0 = 1\\ 0-1 = -1\end{cases} " />

Update weights $w_i \to w_i + \Delta w_i$, where

$\Delta w_i = r (target - prediction) x^i$.

$r$ is called learning rate and should be selected small enough.
Repeat until there is no misclassification anymore. Btw. it can be shown that this procedure converges if the problem is linear separable.

Note: Even in case 1 (prediction is correct) one can update the weights since $\Delta w_i = 0$ :smirk:

## Coding Example
* [perceptron](https://github.com/goepfert/MachineLearning/tree/master/perceptron)


# Multilayer Perceptron

Single Perceptron example was very simple. 

* The output was binary, but what if we want any kind of output (e.g. float)?
* (At least for me) The learning procedure makes some sense but it's falling out of the sky.
* It can only be successfully applied to a linear separable problem! Most interesting problems are not.

|  A && B   | False | True  |
| :-------: | :---: | :---: |
| **False** |   F   |   F   |
| **True**  |   F   |   T   |

| A \|\| B  | False | True  |
| :-------: | :---: | :---: |
| **False** |   F   |   T   |
| **True**  |   T   |   T   |

AND and OR operator are linear separable and can be emulated by a Perceptron. What about XOR (exclusive OR)?

|   A ^ B   | False | True  |
| :-------: | :---: | :---: |
| **False** |   F   |   T   |
| **True**  |   T   |   F   |

False and True cannot be separated by a single line. A single Perceptron cannot even solve basic operation ... 😢

But what about a combination like this:

![xor](https://github.com/goepfert/MachineLearning/blob/master/assets/xor.drawio.svg)

A combination of multiple Perceptrons should be able to solve also non-linear separable problems! Wohoo, but before we need to prepare some little things.


## Matrix Representation

Example of a _fully connected network_ with one hidden layer (output omitted).

![neural_net_1](https://github.com/goepfert/MachineLearning/blob/master/assets/neural_net_1.drawio.svg)

Inputs of layers are commonly written in matrix algebra, thus the hidden layer $h$ can be written as:

<img src="https://latex.codecogs.com/svg.image?\begin{pmatrix}h_1&space;\\h_2&space;\\h_3\end{pmatrix}=&space;\begin{pmatrix}w_{11}&space;&&space;w_{12}&space;\\&space;w_{21}&space;&&space;w_{22}&space;\\&space;w_{31}&space;&&space;w_{32}\end{pmatrix}&space;\begin{pmatrix}x_1&space;\\x_2\end{pmatrix}&space;" title="https://latex.codecogs.com/svg.image?\begin{pmatrix}h_1 \\h_2 \\h_3\end{pmatrix}= \begin{pmatrix}w_{11} & w_{12} \\ w_{21} & w_{22} \\ w_{31} & w_{32}\end{pmatrix} \begin{pmatrix}x_1 \\x_2\end{pmatrix} " />

Which gives e.g.:

$h_1 = w_{11} x_1 + w_{21} x_2$ and so on.

Even with activation functions, that acts e.g. on $h_1$ for being a proper output of the hidden layer, **feeding forward** of signals from layer to layer boils down to simple matrix multiplications. You just need to get your head around of using the right notation of indices. But if the implementation is right, you don't need to worry about it.

A bias node, one for each layer, can be easily added and in most drawings/representation omitted. They are always activated and thus there is no need that they have inputs. Usually they get the index $0$ and can be directly added to the weight matrix. In most ML Libraries (I know of) you don't have do deal with bias and it's automatically included. But at least you should know about it and for what it's good for.

For completness the network and the matrix algebra including bias look like this

![neural_net_2](https://github.com/goepfert/MachineLearning/blob/master/assets/neural_net_2.drawio.svg)

<img src="https://latex.codecogs.com/svg.image?\begin{pmatrix}h_1&space;\\h_2&space;\\h_3\end{pmatrix}=&space;\begin{pmatrix}b_{1}&space;&&space;w_{11}&space;&&space;w_{12}\\b_{2}&space;&&space;w_{21}&space;&&space;w_{22}\\b_{3}&space;&&space;w_{31}&space;&&space;w_{32}\end{pmatrix}&space;\begin{pmatrix}x_0&space;=&space;1\\x_1&space;\\x_2\end{pmatrix}&space;" title="https://latex.codecogs.com/svg.image?\begin{pmatrix}h_1&space;\\h_2&space;\\h_3\end{pmatrix}=&space;\begin{pmatrix}b_{1} & w_{11}&space;&&space;w_{12}\\b_{2} & w_{21}&space;&&space;w_{22}\\b_{3} & w_{31}&space;&&space;w_{32}\end{pmatrix}&space;\begin{pmatrix}x_0 = 1\\x_1&space;\\x_2\end{pmatrix}&space;" />

or written differently:

<img src="https://latex.codecogs.com/svg.image?\begin{pmatrix}h_1&space;\\h_2&space;\\h_3\end{pmatrix}=&space;&space;\begin{pmatrix}b_1\\b_2\\b_3\end{pmatrix}&plus;\begin{pmatrix}w_{11}&space;&&space;w_{12}\\w_{21}&space;&&space;w_{22}\\w_{31}&space;&&space;w_{32}\end{pmatrix}&space;\begin{pmatrix}x_1&space;\\x_2\end{pmatrix}&space;" title="https://latex.codecogs.com/svg.image?\begin{pmatrix}h_1&space;\\h_2&space;\\h_3\end{pmatrix}=&space; \begin{pmatrix}b_1\\b_2\\b_3\end{pmatrix}+\begin{pmatrix}w_{11}&space;&&space;w_{12}\\w_{21}&space;&&space;w_{22}\\w_{31}&space;&&space;w_{32}\end{pmatrix}&space;\begin{pmatrix}x_1&space;\\x_2\end{pmatrix}&space;" />

Which gives e.g.:

$h_1 = b_1 + w_{11} x_1 + w_{21} x_2$ and so on. With the output of the node $h_1^{o} = f(h_1)$, with $f$ being the activation function.

**Notes:**
* The input layer is also written as network nodes, but they don't have an activation function.
* The input of the next layer is the output of the previous layer. This happens for every layer, with it's own weights and biases.
* If the network architecture is defined the only variables in this game (the knobs and dials) are the weights for each signal line. Training refers to findig the optimal weights for the task. You can think of it like an n-dimensional (n: number of weights) optimization problem.
* Dealing with very small and very large numbers at once can be very difficult for a machine. Most commonly one does some sort of normalization of the inputs and sometimes also within the layers.
* Even in this very simple example you already have a lot of pre-choices to make:
   * Number of hidden layers and number of nodes in those layer $\to$ keep it simple, but not simpler
      * e.g. input: 28 x 28 grascale image, output: 0-9, 2 hidden layers with 16 nodes each $\to$ 13002 weights (28 x 28 = 784, 748 x 16 + 16 x 16 + 16 x 10 weights, 16 + 16 + 10 biases)
   * The kind of the activation function
   * The normalization technique
   * What is a good, clever or is there even an optimal way to initialize the weights?
   * Connecting all nodes or are there other techniques? E.g. every input is at first treated equally without any prior knowledge or correlation. Think about the inputs are (flattend) pixel grayscale values or bitmaps of an image.
   * And many more to come! 😃


## The Activation Function

Why do we need an non-linear activation function at all?

* To project values with infinite range to a probabilistic setup where the value range is from -1 to 1 (or sometimes 0 to +1).
  * Inspired by the way neurons work in the brain, they either fire or not, hence a binary output resembles this property.
* The composition of two linear function is a linear function itself. Thus several layers of linear Perceptrons (no or with linear activation function) can always be collapsed into only one layer due to the linearity of all the computations - the same cannot be done with non-linear activation functions. 

Why bother with other activation functions than the step function?

* The learning rule previously outlined for the Perceptron does not work for multiple layers.
  * Specifically it only specifies the correct output for the final output layer, so how in the world should we know how to adjust the weights of Perceptrons in layers before that?
* For the new learning algorithm we want to use some minimization procedure. So the activation function should be differentiable and not zero most of the time.

One of the most popular activation functions is the sigmoid function (sometime also called logistic function):

$\sigma(x) = 1 / (1 + exp(−x))$.

🔗 Show [Activation Functions](https://ujjwalkarn.me/2016/08/09/quick-intro-neural-networks/).

An advantage of the sigmoid is that there is a shortcut to calculating the value of its derivative:

$\sigma^{'}(x) = \sigma(x) (1 - \sigma(x))$.

🔗 Show [A Gentle Introduction To Sigmoid Function](https://machinelearningmastery.com/a-gentle-introduction-to-sigmoid-function/).


## Back propagation

Assume following network with two inputs, two outputs and one hidden layer with two nodes:

![backprop example](https://github.com/goepfert/MachineLearning/blob/master/assets/neural_net_backprop_1.drawio.svg)

With some given weights the result in one arbitrary iteration is:

| Output     | Target      | Error (Target - Output) |
| :--------: | :---------: | :----------------: |
|   $0.7$    |    $1.0$    |    $e_1 = 0.3$     |
|   $0.4$    |     $0$     |    $e_2 = -0.4$    |

_Note_: Sometimes Output is also called Prediction or Actual and Target is denoted as Prediction, Goal or Ideal.

But how does the two errors propagate backwards through the layers so that we can adjust the weights? E.g. $e_{1}$ is influenced by the output of $h_1$ and $h_2$. Compare to feeding forward of one input signal, the error of one output channel propagates back in a similar manner.

From a mathematical point of view we would need to define one global function depending on all parameters (the weights) which gives a good measure of the _goodness_ of the Output or Prediction compared to the desired output or Target. Usually one takes the Error or Loss function, defined by:

$$E = \sum \frac{1}{2} (Target - Output)^{2}$$

_Note_: $1/2$ cancels out when taking the outer derivative.

This is an analytic function, i.e. you can write it down and it's just algebra! Admittedly complicated for many layers, but matrix algebra can help to write it in a more compact and comprehensible way. This Error function spans a multidimensional space where we can now search for an Extrema - Raiders of the global Minimum. 🥇

This can is done by:
1. Check where you are on that surface by just feed forward the signal with the current weights and calculate the Error function.
2. Obtain the direction of the steepest path on that surface for that given point. This is done by calculation the partial derivatives of all variables (the weights). This process is called [gradient descent](https://www.ibm.com/cloud/learn/gradient-descent) and involves some matrix computations, chain rules for taking derivatives and knowing the derivative of the activation function. Here it comes in handy that the sigmoid is pretty easy to derive. For more details see e.g. [A step by step back propagation example](https://mattmazur.com/2015/03/17/a-step-by-step-backpropagation-example/). The gradient can be interpreted as the slope of a tangent (hyperplane) on a given point.
3. Go one small step (learning rate) into the opposite direction by adjusting the weights. Go back to number one and repeat until you are happy with the Error function.

So you know how to change the weights to improve the Loss/Error function but you don't know exactly how much. To not overshoot just go a little step and check where you are. But if you do too tiny steps, it will be a looong walk in the hills. This is ugly but this is the usual procedure. Tweaking the learning rate is part of the natural intelligence between chair and desk.

By the way this is the same concept if you would perform a linear fit to some data points. Smartass comment: In this case you can calculate the direction and the step width in one iteration/calculation, no need for a learning rate. If I would be really smart I would show you why this is not possible here (otherwise you would speed up the training process and make history 😉)

With this knowledge we are now ready to program a simple toy [neural network lib](https://github.com/goepfert/MachineLearning/tree/master/neural_network/lib). Currently this NN can only handle one hidden layer (but any amount of hidden nodes). But for demonstration purpose and for showing the basic principles this is totally OK.


## Examples

Check out the [playground](https://github.com/goepfert/MachineLearning/tree/master/neural_network/examples/playground) in [neural network](https://github.com/goepfert/MachineLearning/tree/master/neural_network) example section to see this network in action. You can choose between different tasks, e.g. solving the above mentioned XOR problem.

If you run one of the examples more often, one can see e.g.:
- The network can be stuck
- Sometimes it learns faster or slower than before
- Even if _converged_ the pattern between different Trainings can differ! What does this tell you?

### xor

Example 1    |  Example 2
:-----------:|:---------------:
![xor example 1](https://github.com/goepfert/MachineLearning/blob/master/assets/nn_xor_example1.PNG) | ![xor example 2](https://github.com/goepfert/MachineLearning/blob/master/assets/nn_xor_example2.PNG)

### random
![random example](https://github.com/goepfert/MachineLearning/blob/master/assets/nn_random_example1.PNG)

### spiral
![spiral example](https://github.com/goepfert/MachineLearning/blob/master/assets/nn_spiral_example1.PNG)

## Doodle Classifier

See readme here: [Doodle example](https://github.com/goepfert/MachineLearning/tree/master/neural_network/examples/doodle)

![Doodle_Butterly_example_1.PNG](https://github.com/goepfert/MachineLearning/blob/master/assets/Doodle_Butterly_example_1.PNG)

# Summary and Outlook

We have written our own simple neural network inspired by nature and showed its performance in a couple of examples. As stated multiple times it's just algebra, nothing is hidden, unknown or spooky nor intelligent.

## Learning process

Divide Dataset into [Training, Validation and Test](https://towardsdatascience.com/train-validation-and-test-sets-72cb40cba9e7)!

Must be set / watched by the user:
- Network topology
- Learning rate (But I heard that there are self adjusting learning rates ... mhh)
- Termination criteria, i.e. after how many training cycles are you happy ([Epoch in Neural Networks](https://www.baeldung.com/cs/epoch-neural-networks))
- [Configure batch size](https://machinelearningmastery.com/gentle-introduction-mini-batch-gradient-descent-configure-batch-size/)

## Caveats
- [Overfitting](https://en.wikipedia.org/wiki/Overfitting) vs. Generalization
- Biased datasets (danger of discrimination!)

## Types of networks 

[Supervised, Unsupervised, Semi-Supervised and Reinforcement learning methods](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb)

## Types of layers

TODO: Softmax, Dropout, CNN, RNN, LSTM, GAN etc.
maybe later, after CNN

Other topics
- transfer learning
- knn
