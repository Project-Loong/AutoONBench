import numpy as np

# Load dataset
def load_field_trial_dataset(path, verbose=False):
    # Use allow_pickle=True to support object arrays (the dataset may contain)
    data = np.load(path, allow_pickle=True)
    if verbose:
        print("Loaded keys:", data.files)
        print("settings:", data['settings'].shape, type(data['settings']))
        print("q_values:", data['q_values'].shape, type(data['q_values']))
    return data

if __name__ == "__main__":
    # Example usage
    loaded_data = load_field_trial_dataset("./dataset/field_trial_dataset.npz", verbose=True)
    settings = loaded_data['settings']      # (13291, 12)
    q_values = loaded_data['q_values']      # (13291, 5)
