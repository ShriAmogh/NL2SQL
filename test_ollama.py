import ollama

# Replace with 'qwen2.5:1.5b', 'qwen2.5-coder:1.5b', or 'deepseek-r1:1.5b'
model_name = "qwen2.5:1.5b"

response = ollama.chat(
    model=model_name,
    messages=[
        {"role": "user", "content": "You have a table named user_activity with two columns: user_id and activity_date. Users can login multiple days in a row.Write a query to find the longest consecutive daily login streak for each user, but with a catch: if a user misses a day, the streak resets"}
    ],
)

print(response["message"]["content"])
