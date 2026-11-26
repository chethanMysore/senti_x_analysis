import sqlite3

from config import DB_CONNECTION_STRING
import re


class DataBaseInterface:
    def __init__(self):
        self.con = None
        self.cur = None

    def connect_to_db(self):
        self.con = sqlite3.connect(DB_CONNECTION_STRING)
        self.cur = self.con.cursor()

    def get_all_data(self, table_name):
        try:
            res = self.cur.execute(f"SELECT * FROM {table_name}")
            return res.fetchall()
        except Exception as ex:
            return {"error": f"DataBase Query Error: {ex}"}

    def insert_data(self, table_name, data=None):
        if data is not None and isinstance(data, list):
            try:
                query = f"INSERT INTO {table_name} VALUES "
                for model_data in data:
                    query += f"{model_data}"
                query = re.sub(r"\),+$", ")", query)
                print(query)
                self.cur.execute(query)
                self.con.commit()
            except Exception as ex:
                return f"DataBase Error: {ex}"
            return "Data successfully inserted"
        return "Empty Data to Insert"

    def close_connection(self):
        self.cur.close()
        self.con.close()
