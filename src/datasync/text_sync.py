import ast
import csv
import pandas as pd
import torch
from tenacity import sleep_using_event
from torch.cpu import synchronize
from transformers import AutoModelForTokenClassification, AutoTokenizer

from configuration import config
from datasync.utils import MysqlReader, Neo4jWriter
from models.predict import Predictor

class TextSynchonizer:
    def __init__(self):
        self.mysql_reader = MysqlReader()
        self.neo4j_writer = Neo4jWriter()
        self.extractor = self._extractor()

    def _extractor(self):
        model = AutoModelForTokenClassification.from_pretrained(config.CHECKPOINT_DIR/'ner'/'best_model')
        tokenizer = AutoTokenizer.from_pretrained(config.CHECKPOINT_DIR/'ner'/'best_model')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return Predictor(model, tokenizer, device)


    def sync_chapter_knowledge(self):
        sql = """
            select id,
                   chapter_name
            from chapter_info
            limit 2000
            offset 4000

            """
        chapter_desc = self.mysql_reader.read(sql)
        ids = [item['id'] for item in chapter_desc]
        desc = [item['chapter_name'] for item in chapter_desc]
        tag_list = self.extractor.extract(desc)

        tag_properties = []
        relations = []
        for id, tags in zip(ids,tag_list):
            for index, tag in enumerate(tags):
                tag_id = '-'.join([str(id),str(index)])
                property = {'id':tag_id, 'name':tag}
                tag_properties.append(property)
                relation = {'start_id':id, 'end_id':tag_id}
                relations.append(relation)
        self.neo4j_writer.write_nodes("Knowledge", tag_properties)
        self.neo4j_writer.write_relations("Have","Chapter","Knowledge",relations)



        print('Tag synchronization finished ')

    def sync_course_knowledge(self):
        # 加载数据集
        df = pd.read_csv(config.DATA_DIR / 'ner' / 'raw' / 'course_knowledge_tags.csv')
        df['knowledge_tags'] = df['knowledge_tags'].apply(ast.literal_eval)
        # 提取id和knowledge_tags列
        course_desc = df[['id', 'knowledge_tags']].to_dict('records')


        #print(course_desc[0:5])


        ids = [item['id'] for item in course_desc]
        desc = [item['knowledge_tags'] for item in course_desc]
        #tag_list = self.extractor.extract(desc)
        print(ids)
        print(desc)

        tag_properties = []
        relations = []
        for id, tags in zip(ids, desc):
            for index, tag in enumerate(tags):
                tag_id = '-'.join([str(id), str(index)])
                property = {'id': tag_id, 'name': tag}
                tag_properties.append(property)

                relation = {'start_id': id, 'end_id': tag_id}
                relations.append(relation)

        print(tag_properties[0:3])
        print(relations[0:3])
        self.neo4j_writer.write_nodes("Knowledge", tag_properties)
        self.neo4j_writer.write_relations("Have", "Course", "Knowledge", relations)



if __name__ == "__main__":
    synchronizer = TextSynchonizer()
    #synchronizer.sync_chapter_knowledge()
    synchronizer.sync_course_knowledge()