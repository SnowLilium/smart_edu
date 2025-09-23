from datasets import load_dataset
from transformers import AutoTokenizer

from configuration import config



def process():
    def filter_none_labels(example):
        return example["label"] is not None
    dataset = load_dataset('json', data_files=str(config.DATA_DIR / 'ner' / 'raw' / 'chapter_info.json'))['train'].filter(filter_none_labels)
    dataset = dataset.remove_columns(['id', 'annotator', 'annotation_id', 'created_at', 'updated_at', 'lead_time'])

    dataset_dict = dataset.train_test_split(test_size=0.2)
    dataset_dict['test'], dataset_dict['valid'] = dataset_dict['test'].train_test_split(test_size=0.5).values()
    print(dataset_dict['train'])

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    print(dataset_dict['train'][0])

    def map_func(example):
        tokens = list(example['text'])
        inputs = tokenizer(tokens, truncation=True, is_split_into_words=True, max_length=128, padding = 'max_length')
        entities = example['label']
        # if entities is None:
        #     entities =[]
        labels = [config.LABELS.index('O')] * len(tokens)
        for entity in entities:
            start = entity['start']
            end = entity['end']
            labels[start:end] = [config.LABELS.index('B')] + [config.LABELS.index('I')] * (end - start -1)
        labels = [-100] + labels + [-100]
        inputs['labels'] = labels
        return inputs

    dataset_dict = dataset_dict.map(map_func,remove_columns=['text','label'])

    dataset_dict.save_to_disk(str(config.DATA_DIR / 'ner' / 'processed'))

    print(dataset_dict['train'][0])



if __name__ == '__main__':
    process()
