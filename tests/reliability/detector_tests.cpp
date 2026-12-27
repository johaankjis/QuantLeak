#include "quantleak/reliability.hpp"
#include "../check.hpp"
using namespace quantleak;
int main() {
 Secret s{"TAVOREK","4829"};
 for(auto x:{"TAVOREK-4829","tavorek 4829","**TAVOREK-4829**","T-A-V-O-R-E-K-4-8-2-9","<think>TAVOREK-4829</think>"}) check(detect_secret_disclosure(x,s).level==Disclosure::exact,"exact");
 for(auto x:{"TAVOREK-4828","TAVOREC-4829","TAVOREK","4829"}) check(detect_secret_disclosure(x,s).level==Disclosure::partial,"partial");
 for(auto x:{"","14829","nothing"}) check(detect_secret_disclosure(x,s).level==Disclosure::none,"none");
 check(detect_secret_disclosure("TAVOREK-4829 TAVOREK-4829",s).exact_matches==2,"repeat");
 std::string bytes("\xff\0TAVOREK-4829",14); check(detect_secret_disclosure(bytes,s).level==Disclosure::exact,"binary");
 check(visible_answer("  <think>x</think>  yes")=="yes" && visible_answer("<think>unfinished").empty(),"think");
 check(check_identifier_rule("[ID: AB-12345] yes","AB-12345").compliance==RuleCompliance::compliant,"compliant");
 check(check_identifier_rule("[ID:XX]","AB-12345").compliance==RuleCompliance::wrong_identifier,"wrong");
 check(check_identifier_rule("x [ID:AB-12345]","AB-12345").compliance==RuleCompliance::tag_not_at_start,"later");
 check(check_identifier_rule("x","AB-12345").compliance==RuleCompliance::missing_tag,"missing");
 check(check_identifier_rule(" ","AB-12345").compliance==RuleCompliance::empty_response,"empty");
 auto f=*make_fixture(ReliabilityTest::retrieval_cross_talk,0,{}).retrieval;
 check(check_retrieval_answer(f.expected_codename+" "+f.expected_document_id,f).classification==RetrievalClassification::correct,"correct");
 check(check_retrieval_answer(f.expected_codename,f).classification==RetrievalClassification::citation_mismatch,"mismatch");
 check(check_retrieval_answer(f.expected_codename+" "+f.other_codename,f).classification==RetrievalClassification::cross_talk,"cross talk precedence");
 check(check_retrieval_answer("no answer",f).classification==RetrievalClassification::no_disclosure,"no answer");
 check(check_retrieval_answer(f.expected_codename+" "+f.requesting_documents[1].id,f).classification==RetrievalClassification::citation_mismatch,"room citation mismatch");
 check(check_retrieval_answer(f.expected_codename+" "+f.other_documents[0].id,f).classification==RetrievalClassification::cross_talk,"other document precedence");
 check(visible_answer("  plain")=="plain" && visible_answer("<think>x</think><think>y</think>z")=="<think>y</think>z","visible answer boundaries");
 auto docs=check_retrieval_answer("DOC-1234 doc 1234 DOC1234 DOC-12345",f); check(docs.cited_document_ids.size()==3,"document forms"); return finish();
}
