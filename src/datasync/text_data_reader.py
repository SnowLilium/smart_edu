import pymysql
from pymysql.cursors import DictCursor

from configuration import config

connection = pymysql.connect(**config.MYSQL_CONFIG)
cursor = connection.cursor(DictCursor)


course_sql = """
        select course_introduce
        from course_info;"""
cursor.execute(course_sql)
results = cursor.fetchall()

with open(config.DATA_DIR/'raw'/'course_info.txt', 'w', encoding='utf-8') as f:
    for res in results:
        f.write(res['course_introduce'])
        f.write('\n')

chapter_sql = """
        select chapter_name
        from chapter_info;"""
cursor.execute(chapter_sql)
results = cursor.fetchall()

with open(config.DATA_DIR/'raw'/'chapter_info.txt', 'w', encoding='utf-8') as f:
    for res in results:
        f.write(res['chapter_name'])
        f.write('\n')


question_sql = """
        select question_txt
        from test_question_info;"""
cursor.execute(question_sql)
results = cursor.fetchall()

with open(config.DATA_DIR/'raw'/'question_info.txt', 'w', encoding='utf-8') as f:
    for res in results:
        f.write(res['question_txt'])
        f.write('\n')

