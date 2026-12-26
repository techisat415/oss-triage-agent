import os, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import psycopg
from src.ingestion.sync_worker import index_nodes
from src.agent.schemas import ChatRequest

def node():
    return dict(id="unique",repository=dict(nameWithOwner="outside/new",primaryLanguage={"name":"Python"},stargazerCount=42,isPrivate=False,isArchived=False),
      title="asyncio HTTP_429",body="src/main.py",number=7,labels=dict(nodes=[]),assignees=dict(nodes=[]),
      comments=dict(nodes=[],totalCount=0),timelineItems=dict(nodes=[]),state="OPEN",createdAt="2025-01-01",updatedAt="2025-01-02")

@unittest.skipUnless(os.getenv("TRIAGE_TEST_DB"),"requires disposable database")
class Database(unittest.TestCase):
    def setUp(self):
        self.c=psycopg.connect(os.environ["DATABASE_URL"])
        self.addCleanup(self.c.close)
        self.c.execute("CREATE SCHEMA fixture; SET search_path=fixture, public")
        for f in ["init","v2"]:
            self.c.execute(Path("db/"+f+".sql").read_text())
        self.embed=patch("src.ingestion.sync_worker.get_embedder").start()
        self.addCleanup(patch.stopall)
        self.embed.return_value.encode.return_value=np.ones((1,768))

    def test_sync(self):
        n=node()
        index_nodes(self.c,[n,n])
        n.update(state="CLOSED",assignees={"nodes":[{"login":"dev"}]})
        index_nodes(self.c,[n])
        self.assertEqual(self.c.execute("select state,assignees from issues").fetchall(),[("CLOSED",["dev"])])
        self.embed.return_value.encode.assert_called_once()
        self.assertEqual(ChatRequest(message="test",repo_size="any").repo_size,"any")

class Discovery(unittest.TestCase):
    def test_live(self):
        from src.ingestion.live import Github,plan_search,discover
        p=plan_search("asyncio",["redis"],repo_size="any")
        api=Github()
        with patch.object(api,"request",return_value={"search":{"nodes":[node()]}}):
            self.assertEqual(discover(api,p,0),[node()])
            p.repo_size="large"
            self.assertFalse(discover(api,p,0))
        with patch.object(api,"request",side_effect=TimeoutError):
            self.assertFalse(discover(api,p,0))
            self.assertTrue(api.errors)

class Retrieval(Database):
    def test_search(self):
        from src.retrieval.hybrid_search import hybrid_search,fuse
        n=node()
        n["body"]="C++ C# useEffect src/main.py v1.2"
        index_nodes(self.c,[n])
        def search(q,**kw):
            return hybrid_search(q,query_vec=[1.]*768,conn=self.c,**kw)
        for term in n["body"].split()+["HTTP_429"]:
            self.assertIn("bm25",search(term,repo_size="any")[0]["channels"])
        self.assertFalse(search("asyncio"))
        self.assertIn("fts",search("asyncio",repo_size="small",baseline=True)[0]["channels"])
        self.assertEqual(fuse({"a":[(1,3)],"b":[(2,4)]})[1][1]["rrf_score"],1/61)

class Skills(unittest.TestCase):
    def test_select(self):
        from src.ingestion.skills import clusters,select
        repos=[dict(nameWithOwner=x,primaryLanguage={"name":x},repositoryTopics={"nodes":[]}) for x in ["React","Python"]]
        with patch("src.ingestion.skills.get_embedder") as e:
            e.return_value.encode.return_value=np.eye(2)
            data=dict(repositories=dict(nodes=repos),pullRequests=dict(nodes=[]))
            items=clusters(data)
            self.assertEqual(select(items,"python")[0]["vector"],[0.,1.])
            self.assertEqual(len(select(clusters(data,items),"recommend")),2)
            e.return_value.encode.assert_called_once()
            self.assertFalse(select([],"backend"))

def available():
    n=node()
    r=n.pop("repository")
    n.update(locked=False,url="issue")
    n["timelineItems"]["pageInfo"]=dict(hasPreviousPage=False)
    return dict(r,issue=n,defaultBranchRef=dict(target=dict(oid="a"*40)))
class Verify(unittest.TestCase):
    def test_blockers(self):
        from src.agent.verification import verify,Selection
        from unittest.mock import Mock
        s=Selection(repo_full_name="outside/new",issue_number=7)
        for field,val in [("state","CLOSED"),("assignees",dict(nodes=[1])),("body","I'm working on this"),("body","No AI contributions"),("timelineItems",dict(nodes=[dict(source=dict(state="OPEN"))],pageInfo=dict(hasPreviousPage=False))),("state","OPEN")]:
            r=available()
            r["issue"][field]=val
            api=Mock()
            api.request.side_effect=[dict(repository=r),dict(files=dict(contributing=None))]
            self.assertEqual(verify(api,s)[0].status,"verified_actionable" if val=="OPEN" else "blocked")
            self.assertEqual(verify(api,s)[0].status,"unverified")

class Code(unittest.TestCase):
    def test_languages(self):
        from src.retrieval.code import parse
        for ext,body in dict(py="def restore(): pass",js="function restore(){}",ts="function restore():void{}",go="func restore() {}",java="class A {void restore(){}}",c="void restore(){}",cpp="void restore(){}",rs="fn restore(){}").items():
            chunks=parse("o/r","a"*40,"a."+ext,"\n"*500+body)
            self.assertTrue(any(c.symbol=="restore" and c.start==501 for c in chunks),ext)

    def test_lazy(self):
        import base64
        from unittest.mock import Mock
        from src.retrieval.code import retrieve
        api=Mock()
        paths=[f"x{i}.py" for i in range(500)]+["src/cache.py","tests/test_cache.py","pytest.ini"]
        def call(path,*a,**kw):
            if "trees" in path:return dict(truncated=False,tree=[dict(path=p,sha=p,type="blob") for p in paths])
            return dict(content=base64.b64encode(b"def restore(): pass"))
        api.request.side_effect=call
        with patch("src.retrieval.code.semantic",return_value=[]):
            evidence,*_=retrieve(api,"o/r","a"*40,"src/cache.py restore")
        self.assertTrue({"src/cache.py","tests/test_cache.py"}<={e.path for e in evidence})
        self.assertLess(api.request.call_count,16)

class Grounding(unittest.TestCase):
    def test_validation(self):
        from src.agent.planning import Selection,GroundedPlan,parse,validate,patch_plan,commands
        s=Selection(repo_full_name="outside/new",issue_number=7)
        sha="a"*40
        source="def restore(): pass"
        e=parse(s.repo_full_name,sha,"a.py",source)[0].model_copy(update={"id":"E1"})
        claim=dict(text="proposal",evidence=["E1"])
        p=GroundedPlan(**s.model_dump(),sha=sha,issue_summary="test",observed=claim,expected="x",hypothesis=claim,
          target_files=[dict(file_path="a.py",action="edit",symbol="restore",reason="x",expected_change="x",evidence=["E1"])],
          implementation_steps=[claim],existing_tests=[],regression_tests=[],risks=[],unresolved_questions=[],edge_cases=[])
        ctx=[{"a.py":source},{"a.py"},False]
        validate(p,s,sha,[e],*ctx)
        for field,value in [("file_path","b.py"),("symbol","fake"),("evidence",["E9"]),("action","create")]:
            bad=p.model_copy(deep=True)
            setattr(bad.target_files[0],field,value)
            with self.assertRaises(ValueError):validate(bad,s,sha,[e],*ctx)
        for change in [dict(start=0),dict(sha="fake"),dict(snippet="other")]:
            with self.assertRaises(ValueError):validate(p,s,sha,[e.model_copy(update=change)],*ctx)
        self.assertIn("unverified",commands([e.model_copy(update=dict(path="pytest.ini"))])[0]["status"])
        from src.agent.verification import Verification
        r=available()
        with patch("src.agent.planning.verify",return_value=(Verification(issue_id="x",status="verified_actionable"),dict(r["issue"],repository=r))),patch("src.agent.planning.retrieve",return_value=([e],*ctx)),patch("src.agent.planning.draft",return_value=bad) as mock:
            self.assertEqual(patch_plan(s)["status"],"abstained")
            self.assertEqual(mock.call_count,2)
