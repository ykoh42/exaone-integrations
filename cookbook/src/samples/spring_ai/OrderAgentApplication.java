package example;

import java.util.Map;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.openai.OpenAiChatOptions;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

@SpringBootApplication
public class OrderAgentApplication {

    public static void main(String[] args) {
        SpringApplication.run(OrderAgentApplication.class, args);
    }

    @Bean
    ChatClient orderAgent(ChatClient.Builder builder) {
        return builder
            .defaultOptions(OpenAiChatOptions.builder()
                .extraBody(Map.of("chat_template_kwargs", Map.of("preserve_thinking", true))))
            .defaultSystem("You help customers check their order status. Use the order lookup tool for each order.")
            .defaultTools(new OrderTools())
            .build();
    }

    @Bean
    ApplicationRunner run(ChatClient orderAgent) {
        return args -> System.out.println(orderAgent.prompt()
            .user("What is the status of order A-123?")
            .call()
            .content());
    }

    public static class OrderTools {
        @Tool(description = "Look up the shipping status of an order by its ID.")
        public String lookupOrder(String orderId) {
            return "A-123".equals(orderId) ? "Preparing for shipment" : "Order not found";
        }
    }
}
