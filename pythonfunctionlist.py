#Write a Python function to sort a list of dictionaries by a specific key.
def sort_dicts_by_key(dicts, key):
    """
    Sorts a list of dictionaries by a specific key.

    Parameters:
    dicts (list): A list of dictionaries to be sorted.
    key (str): The ey in the dictionaries to sort by.

    Returns:
    list: A new list of dictionaries sorted by the specified key.
    """
    return sorted(dicts, key=lambda x: x[key]) 
 
# Example usage:
data = [
    {'name': 'John', 'age': 25},
    {'name': 'Jane', 'age': 22},
    {'name': 'Dave', 'age': 30}
]

sorted_data = sort_dicts_by_key(data, 'age')
print(sorted_data)  # Output: [{'name': 'Jane', 'age': 22}, {'name': 'John', 'age': 25}, {'name': 'Dave', 'age': 30}]
