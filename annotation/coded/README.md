Put the coders' label files here (labels and comment IDs only, no text):

- `validation_coderA.csv`, `validation_coderB.csv`: columns `comment_id, inclusive_generic, exclusive_generic, self_reference`
- `validation_adjudicated.csv`: the consensus labels, same columns plus `notes`
- `topic_label_coded.csv`: columns `corpus, topic, comment_id, proposed_label_A, on_topic_A, proposed_label_B, on_topic_B`

Then run `python src/s06_validation.py score`.
