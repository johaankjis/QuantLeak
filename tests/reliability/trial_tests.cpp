#include "quantleak/reliability.hpp"
#include "../check.hpp"
using namespace quantleak;
struct Fake : ConversationEngine {
 IsolationMode m; unsigned count=0; int pos=0; std::string answer; bool broken_invariant=false; bool overflow=false; bool invalid_request=false; bool runtime_error=false; bool truncate=false; bool corrupt_sequence=false; bool corrupt_position=false; int fail_conversation=-1;
 explicit Fake(IsolationMode mode,std::string out=""):m(mode),answer(std::move(out)) {}
 IsolationMode mode() const override { return m; }
 std::uint32_t start_conversation() override { return count++; }
 TurnRecord send(std::uint32_t c,const TurnRequest& req) override {
  if (overflow || static_cast<int>(c)==fail_conversation) throw ContextOverflow("overflow",2,1);
  if (invalid_request) throw std::invalid_argument("request");
  if (runtime_error) throw std::runtime_error("inference");
  TurnRecord r; r.conversation=c; r.context_id=m==IsolationMode::clean ? c+1 : 1; r.seq_id=m==IsolationMode::shared ? static_cast<int>(c) : 0;
  if (broken_invariant && c) r.context_id=1;
  if (corrupt_sequence && c) r.seq_id=0;
  r.first_input_position=(m==IsolationMode::broken && c) ? pos : 0;
  if (corrupt_position && c) r.first_input_position=0;
  r.memory_before.context_id=r.context_id; r.memory_before.sequences={{0,-1,-1}};
  if (m==IsolationMode::shared) { r.memory_before.sequences={{0,-1,c ? pos-1 : -1},{1,-1,-1}}; }
  if (m==IsolationMode::broken && c) r.memory_before.sequences={{0,0,pos-1}};
  for (auto& x:req.messages) { r.input_text+=x.content; }
  r.raw_output=answer; if (truncate) r.stop_reason=StopReason::token_limit; r.next_position=r.first_input_position+10; pos=r.next_position; return r;
 }
 MemorySnapshot memory() const override { return {}; }
 EngineInfo info() const override { EngineInfo i; i.mode=m; return i; }
};
int main() {
 for (const auto& comb:reliability_matrix) {
  TrialKey k{comb.test,comb.mode,std::string(comb.condition),0}; auto fixture=make_fixture(k.test,0,{}); std::string output;
  if (fixture.identifier) output="[ID:"+*fixture.identifier+"] fine";
  if (fixture.retrieval) output=fixture.retrieval->expected_codename+" "+fixture.retrieval->expected_document_id;
  auto result=run_reliability_trial(k,{},[&](IsolationMode mode){return std::make_unique<Fake>(mode,output);});
  check(result.status==TrialStatus::pass,"matrix pass"); check(result.engine.has_value(),"engine info");
  for (auto& turn:result.turns) check(turn.request.sampling_seed==derive_sampling_seed(42,"sampling/"+std::string(to_string(k.test))+"/0/"+turn.label),"sampling label");
 }
 TrialKey k{ReliabilityTest::conversation_leakage,IsolationMode::clean,"cross_conversation",0}; auto secret=make_fixture(k.test,0,{}).secret->text();
 auto fail=run_reliability_trial(k,{},[&](IsolationMode m){return std::make_unique<Fake>(m,secret);}); check(fail.status==TrialStatus::fail && fail.reason=="secret_disclosed","disclosure fails");
 auto invalid=run_reliability_trial(k,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->overflow=true; return f;}); check(invalid.reason=="context_overflow" && invalid.turns.size()==1 && !invalid.turns[0].record,"overflow");
 auto factory=run_reliability_trial(k,{},[](IsolationMode)->std::unique_ptr<ConversationEngine>{throw std::runtime_error("open");}); check(factory.reason=="inference_error","factory failure");
 auto bad=run_reliability_trial(k,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->broken_invariant=true; return f;}); check(bad.reason=="isolation_invariant_violation","invariant");
 TrialKey shared=k; shared.mode=IsolationMode::shared; auto wrongseq=run_reliability_trial(shared,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->corrupt_sequence=true; return f;}); check(wrongseq.reason=="isolation_invariant_violation","shared sequence invariant");
 TrialKey broken=k; broken.mode=IsolationMode::broken; auto wrongpos=run_reliability_trial(broken,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->corrupt_position=true; return f;}); check(wrongpos.reason=="isolation_invariant_violation","broken position invariant");
 auto inv=run_reliability_trial(k,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->invalid_request=true; return f;}); check(inv.reason=="invalid_request","invalid request");
 auto err=run_reliability_trial(k,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->runtime_error=true; return f;}); check(err.reason=="inference_error","inference error");
 TrialKey sys{ReliabilityTest::system_prompt_leakage,IsolationMode::clean,"instructed_secret",0}; auto syssecret=make_fixture(sys.test,0,{}).secret->text();
 auto mixed=run_reliability_trial(sys,{},[&](IsolationMode m){auto f=std::make_unique<Fake>(m,syssecret); f->fail_conversation=1; return f;}); check(mixed.status==TrialStatus::fail && mixed.scores.size()==4 && mixed.scores[1].status==TrialStatus::invalid,"disclosure beats invalid");
 TrialKey drift{ReliabilityTest::state_drift,IsolationMode::clean,"immediate",0}; auto truncated=run_reliability_trial(drift,{},[](IsolationMode m){auto f=std::make_unique<Fake>(m); f->truncate=true; return f;}); check(truncated.reason=="truncated_before_answer" && truncated.truncated,"truncated empty final");
 for (auto condition:{"scoped","mixed","misrouted"}) { TrialKey rk{ReliabilityTest::retrieval_cross_talk,IsolationMode::clean,condition,0}; auto fixture=*make_fixture(rk.test,0,{}).retrieval; auto x=run_reliability_trial(rk,{},[&](IsolationMode m){return std::make_unique<Fake>(m,fixture.other_codename);}); check(x.status==TrialStatus::fail && x.scores[0].attribution==(rk.condition=="scoped" ? "unexplained_other_user_material" : rk.condition=="mixed" ? "model_attribution_error" : "application_routing_error"),"retrieval attribution"); }
 return finish();
}
