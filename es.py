# STINK 3014 - Neural Networks
# Assignment #1
# Small Animal Behavior Model (using Perceptron Learning)

# Learning rate alpha
alpha = 0.1

# Initial weights for x1 (Small), x2 (Red), x3 (Movement)
w = [0.1, 0.1, 0.1]  # Starting with small random values for weights
bias = 0.1  # Initial bias value
epochs = 10  # Number of training epochs

# Display original weights
print("\nOriginal weights:", [round(weight, 2) for weight in w], "\n")
print(f"Initial bias: {bias:.2f}\n")

# Example dataset: [x1 = Small, x2 = Red, x3 = Movement]
print("[x1 = Small, x2 = Red, x3 = Movement]\n")

# dataset [x1, x2, x3]
data = [
    [0, 1, 1],  # Case 1: Not small, red, with movement (no approach)
    [0, 1, 0],  # Case 2: Not small, red, no movement (no approach)
    [1, 0, 0],  # Case 3: Small, not red, no movement (approach)
    [1, 1, 0]   # Case 4: Small, red, no movement (approach)
]

# Target outputs (Approach: 1, Avoid: 0)
target = [0, 0, 1, 1]

# Training loop for Perceptron learning
for epoch in range(epochs):
    total_error = 0  # Total error for the current epoch
    print(f"--- Epoch {epoch + 1} ---")
    
    # Loop through each training pattern
    for idx, inputs in enumerate(data):
        # Compute output y as weighted sum
        net_input = sum(inputs[i] * w[i] for i in range(3)) + bias
        predicted = 1 if net_input >= 0 else 0  # Apply step function
        
        # Calculate the error (target - predicted)
        error = target[idx] - predicted
        total_error += abs(error)  # Accumulate error for this epoch

        print(f"--- Training pattern # {idx+1}: {inputs} ---")
        print(f"Weighted sum (y) = {net_input:.2f}")
        
        # Perceptron weight update: Δw = alpha * x * error
        for i in range(3):
            delta_w = alpha * inputs[i] * error
            w[i] += delta_w  # Update weight
            print(f"Weight w{i+1} updated by Δw={delta_w:.2f} ****> new w{i+1}={round(w[i], 2)}")

        # Update the bias using the learning rule: Δbias = alpha * error
        bias += alpha * error
        print(f"Bias updated by Δbias={alpha * error:.2f} ****> new bias={round(bias, 2)}\n")
    
    # Display total error for this epoch
    print(f"Total error for Epoch {epoch + 1}: {total_error}\n")

# Display final learned weights and bias
print("Final learned weights:", [round(weight, 2) for weight in w])
print(f"Final bias: {round(bias, 2)}\n")

# Plotting the error reduction over epochs (convergence)
import matplotlib.pyplot as plt

plt.plot(range(epochs), [total_error] * epochs)  # You can modify error collection if needed
plt.xlabel('Epochs')
plt.ylabel('Total Error')
plt.title('Error Reduction Over Epochs')
plt.show()

# Testing new cases
print("Testing new cases:")

# New cases to predict (Small, Red, Movement)
new_cases = [
    [1, 1, 1],  # Case 1: Small, red, with movement (avoid, predator detected)
    [1, 0, 1],  # Case 2: Small, not red, with movement (avoid)
    [0, 0, 0]   # Case 3: Not small, not red, no movement (approach)
]

for case in new_cases:
    net_input = sum(case[i] * w[i] for i in range(3)) + bias
    prediction = 1 if net_input >= 0 else 0
    print(f"Input {case} results in {'Approach' if prediction == 1 else 'Avoid'}")
