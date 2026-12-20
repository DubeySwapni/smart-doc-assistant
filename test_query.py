from query_clean import clean_query

assert clean_query("what do you mean by SMOTE?") == "mean smote"
assert clean_query("is it not good") == "not good"
assert clean_query("what is the") == "what is the"   # all stopwords, so fall back

print("All tests passed")