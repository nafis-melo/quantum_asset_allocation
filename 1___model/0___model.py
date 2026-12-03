# Libraries -------------------------------------------------------------------
import random
import pennylane as rnh
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import optax



# Patch missing core attribute for older library compatibility ----------------
if not hasattr(jax.core, "is_concrete"):
    jax.core.is_concrete = lambda x: isinstance(x, (int, float, bool)) or getattr(x, "aval", None) is None # or fallback logic



# Reproducibility -------------------------------------------------------------
key = jax.random.PRNGKey(1)
random.seed(1)



# Paths -----------------------------------------------------------------------
DATA_DIR = "0___data"



# Data ------------------------------------------------------------------------
X_train = jnp.load(DATA_DIR + "/X_train.npy")
Y_train = jnp.load(DATA_DIR + "/Y_train.npy")
X_test = jnp.load(DATA_DIR + "/X_test.npy")

# Validation
validation = sorted(random.sample(range(0, X_train.shape[0]), 10000))
full_set = set(range(0, X_train.shape[0]))
training = sorted(full_set - set(validation))
X_validation = X_train[validation,:,]
Y_validation = Y_train[validation,:]
X_train = X_train[training,:,]
Y_train = Y_train[training,:]



# Parameters ------------------------------------------------------------------
N_ASSETS = Y_train.shape[1]
N_SERIES = X_train.shape[2]
N_OUTPUT = N_ASSETS
N_QUBITS = N_ASSETS
N_LAYERS = 2



# Define model ----------------------------------------------------------------
# Generate uniform distribution directly in JAX
weights = jax.random.uniform(
    key, 
    shape=(2*N_LAYERS*N_ASSETS, 3), 
    minval=-1, 
    maxval=1
)

# Define the quantum circuit
dev = rnh.device('default.qubit', wires=N_QUBITS)
@rnh.qnode(dev, interface="jax")
def quantum_circuit(angles):
  j = 0
  # Put the initial state in superposition
  for i in range(N_QUBITS):
    rnh.RX(jnp.pi / 4, wires=i)
  for l in range(N_LAYERS):
    for i in range(N_QUBITS):
      rnh.IsingZZ(angles[j], wires=[i, (i + 1) % N_QUBITS]); j += 1
    for i in range(N_QUBITS):
      rnh.RX(angles[j], wires=i); j += 1
  return [rnh.expval(rnh.PauliZ(i)) for i in range(N_OUTPUT)]

@jax.jit
def quantum_neural_network(X, weights):
  # Generate the attention matrix
  mu = weights[:, 0:1]
  var = jax.nn.softplus(weights[:, 1:2]) + 1e-8
  amp = weights[:, 2:3]
  x_domain = jnp.linspace(-1, 1, N_SERIES)
  attention_matrix = amp * jnp.exp(-((x_domain - mu)**2) / (2 * var))
  # Apply attention matrix
  X_tiled = jnp.tile(X, (1, 2*N_LAYERS, 1))
  batch_angles = jnp.sum(attention_matrix * X_tiled, axis=2)
  # See quantum circuit: print(rnh.draw(quantum_circuit)(batch_angles[0,]))
  # Run the quantum circuit
  raw_outputs = jnp.stack(jax.vmap(quantum_circuit)(batch_angles), axis=1)
  # Normalize the outputs to portfiolio weights
  y_pred = jax.nn.softmax(raw_outputs*10, axis=1)
  return y_pred



# Treina o modelo quântico ----------------------------------------------------
@jax.jit
def cost_fn(weights, X, Y):
    y_pred = quantum_neural_network(X, weights)
    loss_per_sample = jnp.sum(Y * y_pred, axis=1)
    return -jnp.mean(loss_per_sample)

# Reduzir learning_rate
optimizer = optax.chain(optax.adam(learning_rate=0.0001))
opt_state = optimizer.init(weights)

# Passo de otimizacao
@jax.jit
def update_step(weights, opt_state, X_batch, Y_batch):
    loss_val, grads = jax.value_and_grad(cost_fn)(weights, X_batch, Y_batch)
    updates, opt_state = optimizer.update(grads, opt_state, weights)
    weights = optax.apply_updates(weights, updates)
    return weights, opt_state, loss_val

# Treinamento
batch_size = 100
n_epochs = 200
losses = jnp.array([])
validation_losses = jnp.array([])
for epoch in range(n_epochs):
  temp_losses = jnp.array([])
  for i in range(0, len(X_train), batch_size):
    X_batch = X_train[i : i + batch_size]
    Y_batch = Y_train[i : i + batch_size]
    # Executa o passo otimizado
    weights, opt_state, current_cost = update_step(weights, opt_state, X_batch, Y_batch)
    # Salva os resultados
    temp_losses = jnp.append(temp_losses, current_cost)
  losses = jnp.append(losses, temp_losses.mean())
  validation_losses = jnp.append(validation_losses, cost_fn(weights, X_validation, Y_validation))
  jnp.save("1___model/weights_"+str(epoch)+".npy", weights)
  # Mostra o progresso a cada epoch
  print(f"Loss: {current_cost:.4f}")
  # Grafico da loss por epoch
  plt.plot(losses/jnp.max(jnp.abs(losses)), label = "Treinamento")
  plt.plot(validation_losses/jnp.max(jnp.abs(validation_losses)), label = "Validacao")
  plt.xlabel("Epoch")
  plt.ylabel("Loss")
  plt.title("Loss per Epoch")
  plt.legend()
  plt.grid()
  plt.show()
  plt.close()

# Select the weights where the validation loss is minimum
weights = jnp.load("1___model/weights_"+str(jnp.argmin(validation_losses))+".npy")



# Run for the test data -------------------------------------------------------
qnn_test = quantum_neural_network(X_test[:,0:N_ASSETS,:], weights)

# Save the output
jnp.save(DATA_DIR + "/qnn_test_"+str(N_LAYERS)+"_layers.npy", qnn_test)