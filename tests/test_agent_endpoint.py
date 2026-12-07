"""Transport contract tests; these do not claim live endpoint acceptance."""
import json
import unittest
from unittest.mock import Mock, patch
from src.agents.workflow import AgentError, ChatEndpoint

class EndpointTests(unittest.TestCase):
    def endpoint(self, payload):
        client = ChatEndpoint('https://example.invalid/v1', 'Qwen/Qwen3.5-9B')
        response = Mock()
        response.read.return_value = json.dumps(payload).encode()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        client.opener = Mock()
        client.opener.open.return_value = response
        return client

    def test_timeout_configuration(self):
        with patch.dict('os.environ', {'AGENT_BASE_URL':'https://example.invalid/v1', 'AGENT_TIMEOUT_SECONDS':'600'}):
            self.assertEqual(ChatEndpoint.from_env().timeout, 600)
            for value in ('0', '601', 'nan', 'inf', 'bad'):
                with patch.dict('os.environ', {'AGENT_TIMEOUT_SECONDS':value}):
                    with self.assertRaises(AgentError): ChatEndpoint.from_env()

    def test_chat_contract(self):
        client = self.endpoint({'choices':[{'finish_reason':'stop','message':{'content':'{"items": []}'}}]})
        self.assertEqual(client('recommendation','Return items',{'request':'cream'}), {'items':[]})
        req = client.opener.open.call_args.args[0]
        body = json.loads(req.data)
        self.assertEqual(req.full_url, 'https://example.invalid/v1/chat/completions')
        self.assertEqual(body['model'], 'Qwen/Qwen3.5-9B')
        self.assertEqual(body['response_format'], {'type':'json_object'})

    def test_truncated_output_rejected(self):
        client = self.endpoint({'choices':[{'finish_reason':'length','message':{'content':'{}'}}]})
        with self.assertRaises(AgentError): client('role','instruction',{})

    def test_model_preflight(self):
        self.endpoint({'data':[{'id':'Qwen/Qwen3.5-9B'}]}).verify()
        for response in ([], {}, {'data':[{}]}, {'data':None}):
            with self.subTest(response=response), self.assertRaises(AgentError):
                self.endpoint(response).verify()

    def test_error_does_not_echo_secret(self):
        client = self.endpoint({})
        client.opener.open.side_effect = OSError('secret-token')
        with self.assertRaises(AgentError) as caught: client.verify()
        self.assertNotIn('secret-token',str(caught.exception))

if __name__ == '__main__': unittest.main()
