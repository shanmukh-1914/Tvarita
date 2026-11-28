"""Run a message through each trusted role using one LLM provider."""
import argparse
from tvarita_ai_engine.conversation import ConversationEngine,AgentRole
from tvarita_ai_engine.conversation.providers import OpenAICompatibleProvider
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("message"); p.add_argument("--model",required=True); p.add_argument("--base-url"); a=p.parse_args()
 engine=ConversationEngine(OpenAICompatibleProvider(a.model,a.base_url))
 for role in AgentRole: print(role.value,engine.chat(a.message,role).text)
if __name__=="__main__": main()
