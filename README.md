Machine Learning Experiments
This repository contains the implementations of the Machine Learning
laboratory experiments, completed using Python and Google Colab as part
of the Machine Learning course at Nanjing University of Information
Science and Technology (NUIST).
  Experiment                                                                                Topic
  Laboratory 1 Linear Regression,
Model Complexity
and Ridge
Regularisation

  Laboratory                                                                               Binary
2   Classification,
Logistic Regression
and Support Vector
Machines
Laboratory 3            Multiclass
Classification and
Softmax Regression
Technologies Used
- Python
- NumPy
- Matplotlib
- scikit-learn (Laboratory 2, only for the SVM)
- Google Colab
Laboratory 1: Linear Regression, Model Complexity and Ridge Regularisation
The experiment focuses on understanding linear regression, the effect of
increasing model complexity, overfitting, and the role of Ridge
Regularisation in improving model generalisation.
Objectives
- Implement Linear Regression using matrix operations and the Normal
  Equation.
- Generate a synthetic dataset and divide it into training and testing
  sets.
- Calculate Mean Squared Error (MSE) to evaluate model performance.
- Understand how increasing the number of input features affects model
  complexity.
- Identify overfitting through training and testing errors.
- Implement Ridge Regression and investigate the effect of different
  regularisation parameters.
Experimental Setup
A synthetic dataset was generated with the following configuration:

  Parameter                  Value
  Number of observations     80
Number of input features   40
Training samples           56
Testing samples            24
Random seed                7
Noise standard deviation   2

The target values were generated using the following equation:

\(y_i = 1 + 3x_{i1} - 2x_{i2} + 1.5x_{i3} + 0.5x_{i4} - x_{i5} + \epsilon_i\)

Only the first five features contribute to the target values, while the
remaining 35 features have zero coefficients.
Experiments
Task 1: Generate and Inspect the Data
- Generated an input matrix containing 80 observations and 40
  features.
- Generated target values using the specified linear equation and
  Gaussian noise.
- Randomly shuffled the observations.
- Divided the dataset into 56 training samples and 24 testing samples.
- Implemented a Mean Squared Error (MSE) function using NumPy.
- Verified the dimensions of the generated datasets.
Task 2: A Compact Linear Regression Model
- Selected only the first five input features.
- Added a bias column to the feature matrix.
- Implemented Linear Regression using the Normal Equation.
- Estimated the model parameters using numpy.linalg.solve().
- Calculated training and testing MSE.
- Created a scatter plot comparing actual and predicted testing
  values.
Task 3: Increase the Model Complexity
- Repeated the regression experiment using all 40 input features.
- Added a bias column, resulting in 41 model parameters.
- Estimated the parameters using the Normal Equation.
- Calculated training MSE, testing MSE, and the Euclidean norm of the
  parameter vector.
- Created a second scatter plot to examine prediction performance.
- Compared the five-feature and 40-feature models to investigate
  overfitting.
Task 4: Ridge Regularisation
- Applied Ridge Regression using all 40 input features.
- Implemented the regularised Normal Equation.
- Evaluated three regularisation parameters:
  - λ = 0.01
  - λ = 0.1
  - λ = 10
- Calculated training MSE, testing MSE, and parameter norms for each
  value.
- Compared the results to investigate the effect of regularisation.
- Created graphs to visualise the relationship between lambda,
  prediction errors, and parameter magnitudes.
Key Results
  Model             Training MSE   Testing MSE   Parameter norm
  5 features        3.5543         4.4627        --
40 features       0.6666         13.5589       5.0131
Ridge, λ = 0.01   0.6765         12.3476       4.8023
Ridge, λ = 0.1    1.0965         8.3322        3.7392
Ridge, λ = 10     11.9263        12.7410       0.3464
Key Learning Outcomes
- How Linear Regression can be implemented using matrix operations.
- Why training and testing datasets are important for evaluating
  machine learning models.
- How increasing the number of features can lead to overfitting.
- Why a lower training error does not necessarily indicate better
  performance on unseen data.
- How Ridge Regularisation controls parameter magnitudes.
- How the regularisation parameter λ affects training error, testing
  error, and model generalisation.
Conclusion
This laboratory demonstrates the relationship between model complexity,
overfitting, and regularisation. The experiments show that increasing
the number of features can reduce training error while increasing
testing error. Ridge Regularisation helps control parameter magnitudes
and can improve generalisation when an appropriate regularisation
strength is selected.

The laboratory provided practical experience in implementing Linear
Regression and Ridge Regression from scratch using NumPy and
interpreting their results through numerical evaluation and
visualisation.
Laboratory 2: Binary Classification, Logistic Regression and Support Vector Machines
The experiment builds a binary classifier from first principles using
the sigmoid function, binary cross-entropy and gradient descent, and
then compares this probabilistic view of classification with the
geometric maximum-margin view of a linear Support Vector Machine (SVM).
Objectives
- Implement the sigmoid function and binary cross-entropy loss.
- Train logistic regression using gradient descent.
- Interpret predicted probabilities and a linear decision boundary.
- Use a linear SVM and identify its support vectors.
- Compare probabilistic and margin-based linear classification.
Experimental Setup
A two-dimensional binary classification dataset was generated with the
following configuration:

  Parameter                  Value
  Number of observations     120 (60 per class)
Number of input features   2
Training samples           84
Testing samples            36
Random seed                11
Covariance of each class   Identity matrix

The two classes were generated from Gaussian distributions:

\(x \mid y=0 \sim \mathcal{N}\left(\begin{bmatrix}-1.2\\-1.0\end{bmatrix}, I\right), \qquad x \mid y=1 \sim \mathcal{N}\left(\begin{bmatrix}1.2\\1.0\end{bmatrix}, I\right)\)

Logistic regression uses the labels $y \in {0, 1}$. For the SVM, the
labels are converted to $y_{SVM} = 2y - 1 \in {-1, +1}$.
Experiments
Task 1: Generate and Inspect the Classification Data
- Generated 60 observations for each class and combined them into one
  dataset.
- Randomly permuted the observations using the same random generator.
- Used the first 84 observations for training and the remaining 36 for
  testing.
- Verified the dimensions of the training and testing arrays.
- Created a scatter plot of the complete dataset using a different
  colour and marker for each class.
Task 2: Sigmoid Probabilities and Cross-Entropy
- Implemented the sigmoid function and checked σ(0) = 0.5, σ(2) ≈
  0.881 and σ(−2) ≈ 0.119.
- Implemented the binary cross-entropy loss with probabilities clipped
  to \(10⁻¹², 1 − 10⁻¹²\).
- Calculated the loss for p = 0.8 with y = 1 and with y = 0.
- Computed the training cross-entropy at w = 0 and b = 0, before any
  update.
Task 3: Train Logistic Regression with Gradient Descent
- Implemented logistic regression directly in NumPy, without a
  pre-built classifier.
- Trained the model with gradient descent (learning rate 0.1, 1000
  iterations).
- Recorded the training cross-entropy at every iteration and plotted
  it.
- Converted probabilities to class labels with the threshold 0.5 and
  calculated training and testing accuracy.
- Plotted the complete dataset with the learned decision boundary.
- Identified the test observations with the probability closest to
  0.5, the largest probability and the smallest probability.
Task 4: A Linear Support Vector Machine
- Converted the labels to {−1, +1}.
- Fitted a soft-margin linear SVM using sklearn.svm.SVC with
  kernel='linear' and C=1.
- Reported w, b, the number of support vectors, and the training and
  testing accuracy.
- Calculated the margin width 2 / ‖w‖₂.
- Plotted the training data, decision boundary, margin boundaries and
  support vectors.
- Compared the SVM boundary with the logistic regression boundary.
Key Results
  Item                           Logistic regression   Linear SVM (C = 1)
  Learned w                      \(1.9078, 1.7761\)    \(0.9298, 1.0909\)
Learned b                      −0.1284               −0.1302
Training accuracy              0.9524                0.9405
Testing accuracy               0.9444                0.9444
Final training cross-entropy   0.1857                --
Support vectors                --                    19
Margin width                   --                    1.3953

The initial training cross-entropy at w = 0 and b = 0 was 0.6931, which
equals ln(2).
Key Learning Outcomes
- How the sigmoid function turns a linear score into a probability.
- Why the initial cross-entropy at zero parameters equals ln(2).
- How gradient descent trains logistic regression and how the loss
  curve shows convergence.
- How predicted probabilities relate to the distance from the decision
  boundary.
- How a linear SVM is determined by its support vectors and margin.
- Why logistic regression and a linear SVM can produce similar
  boundaries even though their learning principles differ.
Conclusion
This laboratory shows that logistic regression and a linear SVM can
solve the same binary classification problem with very similar decision
boundaries. Logistic regression provides class probabilities and is
trained using all observations through the cross-entropy loss, whereas
the SVM is a geometric maximum-margin classifier determined mainly by
its support vectors. On this dataset both methods reached the same
testing accuracy of 0.9444, because the two classes are nearly linearly
separable with only a small overlap.
Laboratory 3: Multiclass Classification and Softmax Regression
This experiment focuses on multiclass classification using Softmax
Regression. The model is implemented from first principles with NumPy
and trained using gradient descent. The experiment also examines
categorical cross-entropy, predicted class probabilities and linear
decision regions.
Objectives
- Generate and inspect a two-dimensional dataset containing three
  Gaussian classes.
- Represent multiclass labels using one-hot encoding.
- Implement a numerically stable Softmax function.
- Implement categorical cross-entropy loss.
- Train Softmax Regression using gradient descent.
- Visualise the training loss and multiclass decision regions.
- Calculate pairwise decision boundary equations.
- Examine the confidence of the model's predictions on unseen
  observations.
Experimental Setup
A three-class dataset was generated with the following configuration:

  Parameter                  Value
  Number of observations     150 (50 per class)
Number of input features   2
Number of classes          3
Training samples           105
Testing samples            45
Random seed                17
Covariance of each class   0.8I
Class 1 mean               (−2.0, −1.0)
Class 2 mean               (2.0, −1.0)
Class 3 mean               (0.0, 2.0)

The training labels were converted into one-hot vectors with three
columns, one for each class.
Experiments
Task 1: Generate and Inspect the Multiclass Data
- Generated 50 observations for each of the three classes from
  two-dimensional Gaussian distributions.
- Combined the observations and randomly shuffled the dataset.
- Used the first 105 observations for training and the remaining 45
  for testing.
- Converted the training labels into a one-hot encoded matrix.
- Checked the dimensions of the dataset and created a scatter plot to
  show the three classes.
Task 2: Softmax Probabilities and Categorical Cross-Entropy
- Implemented a numerically stable Softmax function by subtracting the
  maximum score before exponentiation.
- Tested the function with the score vectors (1, 2, 3) and (1001,
  1002, 1003).
- Verified that the resulting probabilities summed to 1.
- Implemented categorical cross-entropy with probability clipping to
  avoid taking the logarithm of zero.
- Tested the loss using the target vector (0, 1, 0) and probabilities
  (0.20, 0.50, 0.30).
Task 3: Train Softmax Regression with Gradient Descent
- Initialised the weight matrix and bias vector with zeros.
- Implemented the model using the Softmax function and a linear score
  function.
- Trained the model using gradient descent with a learning rate of 0.1
  for 1,500 iterations.
- Recorded the training cross-entropy during training and plotted the
  loss curve.
- Calculated the training and testing accuracy using the class with
  the highest predicted probability.
Task 4: Probabilities and Decision Regions
- Created a rectangular grid with 400 points along each feature axis,
  giving 160,000 grid locations.
- Calculated class probabilities for every grid location and assigned
  each point to the class with the highest probability.
- Plotted the three decision regions and overlaid the training
  observations.
- Calculated the three pairwise decision boundary equations from the
  learned weights and biases.
- Identified the most confident and least confident observations in
  the test set.
Key Results
Softmax and Cross-Entropy
  Test                               Result
  Softmax for (1, 2, 3)              \(0.09003057, 0.24472847,
                                     0.66524096\)

  Softmax for (1001, 1002, 1003)     \(0.09003057, 0.24472847,
                                     0.66524096\)

  Sum of probabilities               Approximately 1.0
Categorical cross-entropy          0.693147
Training Results
  Item                             Result
  Initial training cross-entropy   1.098612 (log 3)
Final training cross-entropy     0.054800
Training accuracy                0.9810 (103 of 105)
Testing accuracy                 0.9333 (42 of 45)

The learned weight matrix was:
[[-2.76758072, -1.29511151],
 [ 2.67045267, -0.95808364],
 [ 0.09712805,  2.25319515]]
The learned bias vector was:
[0.00142685, -0.77795878, 0.77653193]
Pairwise Decision Boundaries
The learned pairwise decision boundary equations were:

  Class pair           Decision boundary
  Class 1 vs Class 2   −5.4380x1 − 0.3370x2 + 0.7794 = 0
Class 1 vs Class 3   −2.8647x1 − 3.5483x2 − 0.7751 = 0
Class 2 vs Class 3   2.5733x1 − 3.2113x2 − 1.5545 = 0
Prediction Confidence
- Most confident: Test observation 2. The true and predicted class
  were both Class 1. Its maximum class probability was 0.99999876.
- Least confident: Test observation 26. Its true class was Class
  2, while the model predicted Class 3. Its maximum class probability
  was 0.47890161.
Key Learning Outcomes
- How Softmax converts class scores into probabilities that sum to 1.
- Why subtracting the maximum score makes Softmax numerically stable.
- How categorical cross-entropy measures the probability assigned to
  the true class.
- Why the initial loss equals log(3) when all three classes have equal
  probability.
- How gradient descent trains a multiclass classifier.
- How training loss and testing accuracy help evaluate model
  performance.
- How pairwise score comparisons produce linear decision boundaries.
- Why linear Softmax Regression has limitations when class boundaries
  are nonlinear.
- How probability vectors provide information about prediction
  confidence.
Conclusion
This laboratory demonstrates how Softmax Regression can be used for
multiclass classification. The model was implemented from first
principles using NumPy, with a numerically stable Softmax function,
categorical cross-entropy and gradient descent. The training loss
decreased from 1.0986 to 0.0548 after 1,500 iterations. The model
achieved 98.10% training accuracy and 93.33% testing accuracy. The
decision-region plot showed three class regions separated by linear
boundaries. The experiment provided practical experience in multiclass
probability prediction, model training and the interpretation of
decision regions.
How to Run
The experiments were implemented in Google Colab.
1. Clone or download this repository.
2. Open the Jupyter Notebook of the experiment in Google Colab.
3. Make sure the required libraries are installed.
4. Execute the notebook cells in sequential order, starting from the
   environment setup.
5. Observe the numerical results and generated graphs for each task.
Required libraries:
pip install numpy matplotlib scikit-learn
Course: Machine Learning

Laboratories: Laboratory 1, Laboratory 2 and Laboratory 3

Institution: Nanjing University of Information Science and
Technology (NUIST)

Academic Year: 2026--2027
